import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from mask.utils import ndc2Pixel, transformPoint4x4

# 12 edges of an axis-aligned box defined by 8 corner indices.
BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def project_gaussian_centers(xyz: torch.Tensor, view) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project Gaussian centers to pixel coordinates and camera-space depth."""
    proj_matrix = view.full_proj_transform.to(xyz.device)
    p_hom = transformPoint4x4(xyz, proj_matrix)
    p_hom_z = p_hom[:, 2]
    p_w = 1.0 / (p_hom[:, 3:] + 1e-8)
    p_proj = p_hom[:, :3] * p_w
    px = ndc2Pixel(p_proj[:, 0], view.image_width)
    py = ndc2Pixel(p_proj[:, 1], view.image_height)
    return px, py, p_hom_z


def _percentile_bounds(points: torch.Tensor, percentile: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return symmetric percentile min/max; percentile=0 uses hard min/max."""
    if percentile <= 0:
        return points.min(dim=0).values, points.max(dim=0).values
    lo_q = percentile / 2.0
    hi_q = 100.0 - lo_q
    bbox_min = torch.quantile(points, lo_q / 100.0, dim=0)
    bbox_max = torch.quantile(points, hi_q / 100.0, dim=0)
    return bbox_min, bbox_max


def classify_gaussians_from_render_votes(
    gaussians,
    views,
    render_fn,
    pipeline,
    background,
    classifier: torch.nn.Module,
    num_classes: int,
    opacity_threshold: float = 0.05,
    min_vote_ratio: float = 0.5,
    depth_aware: bool = True,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Assign Gaussians using the same rendered labels as objects_pred.

    Only Gaussians with opacity >= opacity_threshold participate. When depth_aware
    is True, a Gaussian receives a vote only if it is the front-most opaque Gaussian
    at its projected pixel (closest surface point), which better matches rendering.
    """
    xyz = gaussians.get_xyz.detach()
    opacity = gaussians.get_opacity.detach().squeeze(-1)
    opaque = opacity >= opacity_threshold
    num_gaussians = xyz.shape[0]
    vote_counts = torch.zeros(num_gaussians, num_classes, device=xyz.device, dtype=torch.long)

    for view in views:
        view = view.to(xyz.device)
        rendering_obj = render_fn(view, gaussians, pipeline, background)["render_seg"]
        pred_obj = classifier(rendering_obj).argmax(dim=0)

        px, py, p_hom_z = project_gaussian_centers(xyz, view)
        px_i = torch.round(px).long()
        py_i = torch.round(py).long()
        flat = py_i * view.image_width + px_i

        in_bounds = (
            opaque
            & (p_hom_z > 0)
            & (px_i >= 0) & (px_i < view.image_width)
            & (py_i >= 0) & (py_i < view.image_height)
        )
        if not in_bounds.any():
            continue

        idx = in_bounds.nonzero(as_tuple=True)[0]
        flat_v = flat[in_bounds]
        depth_v = p_hom_z[in_bounds]

        if depth_aware:
            # Keep only the front-most Gaussian per pixel (smallest camera-space depth).
            order = torch.argsort(depth_v)
            flat_sorted = flat_v[order]
            idx_sorted = idx[order]
            is_first = torch.ones_like(flat_sorted, dtype=torch.bool)
            is_first[1:] = flat_sorted[1:] != flat_sorted[:-1]
            idx = idx_sorted[is_first]
            flat_v = flat_sorted[is_first]

        sampled = pred_obj.view(-1)[flat_v]
        foreground = sampled != 0
        if not foreground.any():
            continue

        idx = idx[foreground]
        sampled = sampled[foreground]
        vote_counts[idx, sampled] += 1

    labels = torch.zeros(num_gaussians, device=xyz.device, dtype=torch.long)
    object_votes = vote_counts[:, 1:]
    total_object_votes = object_votes.sum(dim=1)
    has_object_votes = total_object_votes > 0
    confident = torch.zeros(num_gaussians, dtype=torch.bool, device=xyz.device)
    if has_object_votes.any():
        winners = object_votes.argmax(dim=1) + 1
        winner_votes = object_votes.max(dim=1).values
        confident = has_object_votes & (
            winner_votes.float() / total_object_votes.clamp(min=1).float() >= min_vote_ratio
        )
        labels[confident] = winners[confident]

    stats = {
        "total_gaussians": num_gaussians,
        "opaque_gaussians": int(opaque.sum().item()),
        "labeled_gaussians": int((labels > 0).sum().item()),
        "confident_gaussians": int(confident.sum().item()),
    }
    return labels, stats


def _filter_largest_dbscan_cluster(
    points: torch.Tensor,
    eps: float,
    min_samples: int,
) -> torch.Tensor:
    """Keep only the largest spatially connected cluster (drops floaters/noise).

    Returns a boolean mask over `points` (same length as points.shape[0]).
    If DBSCAN finds no clusters, returns all-True (fallback to unfiltered points).
    """
    try:
        from sklearn.cluster import DBSCAN
    except ImportError as exc:
        raise ImportError(
            "bbox_use_dbscan requires scikit-learn. Install with: pip install scikit-learn"
        ) from exc

    points_np = points.detach().cpu().numpy()
    cluster_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points_np)

    valid = cluster_labels[cluster_labels >= 0]
    if valid.size == 0:
        return torch.ones(points.shape[0], dtype=torch.bool, device=points.device)

    unique_labels, counts = np.unique(valid, return_counts=True)
    largest_id = unique_labels[np.argmax(counts)]
    keep = cluster_labels == largest_id
    return torch.from_numpy(keep).to(device=points.device)


def compute_class_bboxes(
    gaussians,
    gaussian_labels: torch.Tensor,
    min_gaussians: int = 100,
    opacity_threshold: float = 0.05,
    percentile: float = 2.0,
    use_dbscan: bool = False,
    dbscan_eps: float = 0.1,
    dbscan_min_samples: int = 10,
) -> Dict[int, Dict[str, List[float]]]:
    """Compute axis-aligned 3D bounding boxes for foreground Gaussian groups.

    When use_dbscan is True, keeps only the largest DBSCAN cluster per class
    before percentile bounds, removing disconnected semantic floaters.
    """
    xyz = gaussians.get_xyz.detach()
    opacity = gaussians.get_opacity.detach().squeeze(-1)
    visible = opacity >= opacity_threshold

    bboxes: Dict[int, Dict[str, List[float]]] = {}
    for class_id in torch.unique(gaussian_labels).tolist():
        if class_id == 0:
            continue
        mask = visible & (gaussian_labels == class_id)
        count = int(mask.sum().item())
        if count < min_gaussians:
            continue

        points = xyz[mask]

        if use_dbscan:
            cluster_keep = _filter_largest_dbscan_cluster(
                points, eps=dbscan_eps, min_samples=dbscan_min_samples,
            )
            points = points[cluster_keep]
            count = int(points.shape[0])
            if count < min_gaussians:
                continue

        bbox_min, bbox_max = _percentile_bounds(points, percentile)
        bboxes[int(class_id)] = {
            "min": bbox_min.cpu().tolist(),
            "max": bbox_max.cpu().tolist(),
            "num_gaussians": count,
        }

    return bboxes


def save_class_bboxes(bboxes: Dict[int, Dict], output_path: str, class_names: Dict[int, str] = None) -> None:
    serializable = {}
    for class_id, values in sorted(bboxes.items()):
        entry = dict(values)
        if class_names and class_id in class_names:
            entry["name"] = class_names[class_id]
        serializable[str(class_id)] = entry
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)


def load_class_names(source_path: str) -> Dict[int, str]:
    """Map class id 1..N to lines from classes.txt when available."""
    classes_file = os.path.join(source_path, "classes.txt")
    if not os.path.exists(classes_file):
        return {}
    with open(classes_file) as f:
        names = [line.strip() for line in f if line.strip()]
    return {i + 1: name for i, name in enumerate(names)}


def aabb_corners(bbox_min: List[float], bbox_max: List[float]) -> np.ndarray:
    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max
    return np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )


def project_world_points(points: torch.Tensor, view) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project world-space points to pixel coordinates."""
    proj_matrix = view.full_proj_transform.to(points.device)
    p_hom = transformPoint4x4(points, proj_matrix)
    p_hom_z = p_hom[:, 2]
    p_w = 1.0 / (p_hom[:, 3:] + 1e-8)
    p_proj = p_hom[:, :3] * p_w
    p_proj[:, 0] = ndc2Pixel(p_proj[:, 0], view.image_width)
    p_proj[:, 1] = ndc2Pixel(p_proj[:, 1], view.image_height)
    return p_proj[:, :2], p_hom_z


def draw_class_bboxes_on_image(
    image_rgb: np.ndarray,
    bboxes: Dict[int, Dict],
    view,
    id2rgb_fn,
    line_thickness: int = 2,
) -> np.ndarray:
    """Draw projected 3D class bounding boxes onto an RGB uint8 image.

    Supports both axis-aligned boxes (stored as 'min'/'max') and PCA-aligned
    oriented boxes (stored as 'corners': list of 8 [x,y,z]).
    """
    canvas = image_rgb.copy()
    device = view.world_view_transform.device

    for class_id, bbox in sorted(bboxes.items()):
        if "corners" in bbox:
            # OBB path: corners already in world space
            corners_np = np.array(bbox["corners"], dtype=np.float32)  # (8, 3)
        else:
            # AABB fallback
            corners_np = aabb_corners(bbox["min"], bbox["max"])

        corners_t = torch.tensor(corners_np, dtype=torch.float32, device=device)
        pixels, depth = project_world_points(corners_t, view)
        pixels = pixels.cpu().numpy().astype(np.int32)
        depth = depth.cpu().numpy()

        color_rgb = id2rgb_fn(int(class_id))
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))

        for i, j in BOX_EDGES:
            if depth[i] <= 0 or depth[j] <= 0:
                continue
            pt1 = (int(pixels[i, 0]), int(pixels[i, 1]))
            pt2 = (int(pixels[j, 0]), int(pixels[j, 1]))
            cv2.line(canvas, pt1, pt2, color_bgr, line_thickness, lineType=cv2.LINE_AA)

    return canvas


def align_bboxes_to_bestfit(
    bboxes3d: Dict[int, Dict],
    pointcloud: torch.Tensor,
    gaussian_labels: torch.Tensor,
) -> Dict[int, Dict]:
    """Replace axis-aligned bboxes with oriented bounding boxes (OBBs).

    Axes are estimated by plain PCA (thin SVD) on the AABB-filtered Gaussians.
    The bounding-box **extents** are computed from all AABB-filtered points, so
    the box still fully encloses protrusions.

    Corner ordering matches ``aabb_corners`` / ``BOX_EDGES`` so that
    ``draw_class_bboxes_on_image`` and ``project_world_points`` work unchanged.

    Args:
        bboxes3d        : AABB dict produced by ``compute_class_bboxes``.
        pointcloud      : (N, 3) world-space Gaussian centres.
        gaussian_labels : (N,) long tensor — label per Gaussian (0 = bg).

    Returns:
        New dict in the same format as *bboxes3d* but with 'corners' (8×3),
        'center', 'axes', and 'half_extents' instead of 'min'/'max'.
    """
    pts_all = pointcloud.detach().cpu().numpy().astype(np.float64)
    labels_np = gaussian_labels.detach().cpu().numpy()

    adj_boxes: Dict[int, Dict] = {}
    for class_id, bbox in bboxes3d.items():
        # Start from the label-matched set, then restrict to the AABB spatial
        # region.  The AABB in bboxes3d was already computed post-DBSCAN and
        # post-percentile, so this pre-filter discards floaters / outliers that
        # were stripped during compute_class_bboxes before we run axes estimation.
        sel_label = labels_np == class_id
        pts_label = pts_all[sel_label]
        if pts_label.shape[0] == 0:
            adj_boxes[class_id] = bbox
            continue

        lo = np.array(bbox["min"], dtype=np.float64)
        hi = np.array(bbox["max"], dtype=np.float64)
        inside = np.all((pts_label >= lo) & (pts_label <= hi), axis=1)
        pts = pts_label[inside]

        if pts.shape[0] < 4:
            adj_boxes[class_id] = bbox
            continue

        # ── Axis estimation: plain PCA via thin SVD ──────────────────────
        center_tmp = pts.mean(axis=0)
        try:
            _, _, Vt = np.linalg.svd(pts - center_tmp, full_matrices=False)
        except np.linalg.LinAlgError:
            adj_boxes[class_id] = bbox
            continue
        axes = Vt
        if np.linalg.det(axes) < 0:
            axes[2] *= -1

        # ── OBB extents in the chosen axes frame ─────────────────────────
        # Use the mean of all AABB-filtered pts as the geometric anchor;
        # extents are projected from ALL pts so protrusions are enclosed.
        center = pts.mean(axis=0)
        projected = (pts - center) @ axes.T  # (N, 3) — points in axes frame
        proj_min = projected.min(axis=0)     # (3,)
        proj_max = projected.max(axis=0)

        half_extents = (proj_max - proj_min) / 2.0          # (3,)
        local_center_offset = (proj_min + proj_max) / 2.0   # centroid shift in axes frame
        world_center = center + local_center_offset @ axes   # (3,) in world space

        # ── 8 corners in world space (same winding as aabb_corners) ──────
        # The aabb_corners order (for BOX_EDGES compatibility) is:
        #   0: (-, -, -)   1: (+, -, -)   2: (+, +, -)   3: (-, +, -)
        #   4: (-, -, +)   5: (+, -, +)   6: (+, +, +)   7: (-, +, +)
        signs = np.array(
            [
                [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
                [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1],
            ],
            dtype=np.float64,
        )
        # Each row of (signs * half_extents) is a local offset; rotate to world.
        corners = world_center + (signs * half_extents) @ axes  # (8, 3)

        entry: Dict = {
            "center":       world_center.tolist(),
            "axes":         axes.tolist(),          # 3×3; row i = i-th principal axis
            "half_extents": half_extents.tolist(),  # half-widths along each axis
            "corners":      corners.tolist(),       # 8 world-space corners (BOX_EDGES order)
            "num_gaussians": bbox["num_gaussians"],
        }
        if "name" in bbox:
            entry["name"] = bbox["name"]

        adj_boxes[class_id] = entry

    return adj_boxes