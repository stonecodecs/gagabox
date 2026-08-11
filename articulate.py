#
# Copyright (C) 2024, Gaga
# Gaga research group, https://github.com/weijielyu/Gaga
# All rights reserved.
#
# ------------------------------------------------------------------------
# Articulation estimation from per-state 3D bounding boxes.
#
# This single file owns *all* of the articulation computations that used to be
# entangled with render.py:
#
#   [extract]  Per-state oriented 3D bounding boxes (OBBs) for every part,
#              parameterised as (center, scale, rotation) / quaternion.
#   [init]     Closed-form joint initialisation from the state-0 -> state-1
#              relative box transform (dR, dT, theta, joint type, axis, offset).
#   [refine]   Differentiable refinement of (theta, axis, offset) by rendering
#              the transformed Gaussians and supervising with GT RGB + depth.
#
# render.py keeps doing *only* rendering: it imports
# ``compute_and_save_class_bboxes`` from here for the --render_bboxes path, so
# the original pipeline still runs unchanged.
#
# Nothing in this file is invoked unless you run ``python articulate.py`` (or
# pass --render_bboxes to render.py, which only borrows the extraction helper),
# so all previous behaviour is preserved.

import json
import os
from argparse import ArgumentParser
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from arguments import ModelParams, PipelineParams, RenderParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.general_utils import safe_state
from mask.utils import id2rgb
from utils.graphics_utils import getWorld2View2
from utils.pose_utils import generate_ellipse_path
from utils.bbox_utils import (
    _filter_largest_dbscan_cluster,
    _percentile_bounds,
    align_bboxes_to_bestfit,
    classify_gaussians_from_render_votes,
    compute_class_bboxes,
    load_class_names,
    save_class_bboxes,
)


# =============================================================================
# Section 0.  Small rotation / quaternion / geometry helpers (numpy)
# =============================================================================

def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (3x3) -> unit quaternion [w, x, y, z]."""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def axis_angle_from_matrix(dR: np.ndarray) -> Tuple[np.ndarray, float]:
    """Recover (unit axis, angle) of a 3x3 rotation matrix.

    angle = arccos((trace(dR) - 1) / 2).
    The axis is the eigenvector of dR for eigenvalue 1, with its sign chosen so
    that a *positive* rotation by ``angle`` about ``axis`` reproduces dR (sign
    taken from the skew-symmetric part of dR).
    """
    dR = np.asarray(dR, dtype=np.float64)
    cos_theta = np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))

    # Eigenvector for eigenvalue 1 (the invariant rotation axis).
    eigvals, eigvecs = np.linalg.eig(dR)
    k = int(np.argmin(np.abs(eigvals - 1.0)))
    axis = np.real(eigvecs[:, k])
    n = np.linalg.norm(axis)
    if n < 1e-9:
        axis = np.array([0.0, 0.0, 1.0])
    else:
        axis = axis / n

    # Disambiguate sign using the skew (antisymmetric) part: for a rotation by
    # +theta about +axis, [dR - dR^T]^vee = 2 sin(theta) * axis.
    skew = np.array([
        dR[2, 1] - dR[1, 2],
        dR[0, 2] - dR[2, 0],
        dR[1, 0] - dR[0, 1],
    ])
    if np.dot(skew, axis) < 0.0:
        axis = -axis
    return axis, theta


def rodrigues_torch(axis: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Differentiable axis-angle -> rotation matrix (3x3), Rodrigues' formula.

    R = I + sin(theta) K + (1 - cos(theta)) K^2,   K = skew(unit axis).
    """
    a = axis / (axis.norm() + 1e-12)
    K = torch.zeros(3, 3, dtype=a.dtype, device=a.device)
    K[0, 1], K[0, 2] = -a[2], a[1]
    K[1, 0], K[1, 2] = a[2], -a[0]
    K[2, 0], K[2, 1] = -a[1], a[0]
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    return eye + torch.sin(theta) * K + (1.0 - torch.cos(theta)) * (K @ K)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of two batches of quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def quat_from_axis_angle_torch(axis: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Differentiable axis-angle -> unit quaternion [w, x, y, z]."""
    a = axis / (axis.norm() + 1e-12)
    half = theta * 0.5
    return torch.cat([torch.cos(half).view(1), torch.sin(half) * a], dim=0)


# =============================================================================
# Section 1.  Oriented bounding box (OBB) fitting
# =============================================================================

def obb_from_points(points: np.ndarray) -> Optional[Dict]:
    """Fit an oriented bounding box to a (M, 3) point set via plain PCA (SVD).

    Returns a dict with:
        center : (3,)     world-space box centre
        R      : (3, 3)   columns are the box basis vectors e1, e2, e3 (SO(3))
        scale  : (3,)     full side lengths (= 2 * half extents) along e1,e2,e3
        quat   : (4,)     quaternion [w,x,y,z] of R
    Local<->world:  x_world = center + R @ x_local.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 4:
        return None

    mean = pts.mean(axis=0)
    try:
        _, _, Vt = np.linalg.svd(pts - mean, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    axes_rows = Vt
    if np.linalg.det(axes_rows) < 0:
        axes_rows[2] *= -1.0

    proj = (pts - mean) @ axes_rows.T
    proj_min = proj.min(axis=0)
    proj_max = proj.max(axis=0)
    half = (proj_max - proj_min) / 2.0
    local_center = (proj_min + proj_max) / 2.0
    center = mean + local_center @ axes_rows

    R = axes_rows.T
    return {
        "center": center,
        "R": R,
        "scale": 2.0 * half,
        "quat": quat_from_matrix(R),
    }


def match_axes(R_ref: np.ndarray, R: np.ndarray, scale_ref: np.ndarray, scale: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Permute/flip the columns of R so each aligns with the matching column of
    R_ref (resolving PCA's sign/order ambiguity).  ``scale`` is reordered to
    follow the same permutation.  A final sign flip keeps det(R) = +1.

    This is essential: dR = R2 @ R1^T is only the *physical* relative rotation
    if the two frames label their axes consistently; otherwise a 90/180 deg
    relabelling would masquerade as articulation.
    """
    R_ref = np.asarray(R_ref, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    C = R_ref.T @ R                     # C[i, j] = <ref_i, col_j>
    absC = np.abs(C).copy()

    perm = [-1, -1, -1]
    signs = [1.0, 1.0, 1.0]
    for _ in range(3):
        i, j = np.unravel_index(int(np.argmax(absC)), absC.shape)
        perm[i] = j
        signs[i] = 1.0 if C[i, j] >= 0 else -1.0
        absC[i, :] = -1.0
        absC[:, j] = -1.0

    R_aligned = np.zeros((3, 3))
    scale_aligned = np.zeros(3)
    for i in range(3):
        R_aligned[:, i] = signs[i] * R[:, perm[i]]
        scale_aligned[i] = scale[perm[i]]

    if np.linalg.det(R_aligned) < 0:
        # Flip the axis whose alignment is weakest to restore a proper rotation.
        weakest = int(np.argmin([abs(C[i, perm[i]]) for i in range(3)]))
        R_aligned[:, weakest] *= -1.0
    return R_aligned, scale_aligned


# =============================================================================
# Section 2.  Per-state geometry: masked GT-depth back-projection
# =============================================================================

def _depth_path_for_view(source_path: str, image_name: str) -> Optional[str]:
    """Map a PartnetVideo image_name (e.g. 's0_tr_0007') to its GT depth .npy.

    s0 -> multiview_static, s1 -> multiview_static_start; tr -> train, te -> test.
    """
    parts = image_name.split("_")
    if len(parts) < 3:
        return None
    state_tag, split_tag, stem = parts[0], parts[1], parts[2]
    subdir = "multiview_static" if state_tag == "s0" else "multiview_static_start"
    split = "train" if split_tag == "tr" else "test"
    path = os.path.join(source_path, subdir, split, "depth", stem + ".npy")
    return path if os.path.exists(path) else None


def _load_depth(path: str, width: int, height: int) -> Optional[np.ndarray]:
    """Load a depth map and resize (nearest) to (height, width) if needed."""
    depth = np.load(path).astype(np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    if depth.shape != (height, width):
        import cv2
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    return depth


def _foreground_mask(view, device) -> Optional[torch.Tensor]:
    """Boolean (H, W) mask of the object (any non-background associated label)."""
    if getattr(view, "objects", None) is None:
        return None
    labels = view.objects.to(device)
    if labels.shape != (view.image_height, view.image_width):
        import cv2
        labels_np = cv2.resize(
            labels.cpu().numpy().astype(np.int32),
            (view.image_width, view.image_height),
            interpolation=cv2.INTER_NEAREST,
        )
        labels = torch.from_numpy(labels_np).to(device)
    return labels > 0


def unproject_depth_to_world(depth: torch.Tensor, view) -> torch.Tensor:
    """Back-project a (H, W) camera-space depth map to (H, W, 3) world points.

    Inverts exactly the projection this codebase uses:
      ndc_x = (2*px + 1)/W - 1,  x_cam = ndc_x * z * tan(FoVx/2)
      ndc_y = (2*py + 1)/H - 1,  y_cam = ndc_y * z * tan(FoVy/2)
      [x,y,z,1]_world = [x,y,z,1]_cam @ inverse(world_view_transform)
    """
    H, W = depth.shape
    device = depth.device
    tanfovx = float(np.tan(view.FoVx * 0.5))
    tanfovy = float(np.tan(view.FoVy * 0.5))

    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ndc_x = (2.0 * xs + 1.0) / W - 1.0
    ndc_y = (2.0 * ys + 1.0) / H - 1.0
    z = depth
    x_cam = ndc_x * z * tanfovx
    y_cam = ndc_y * z * tanfovy

    cam = torch.stack([x_cam, y_cam, z, torch.ones_like(z)], dim=-1)  # (H, W, 4)
    inv_wv = torch.inverse(view.world_view_transform).to(device)
    world = cam.reshape(-1, 4) @ inv_wv
    world = world[:, :3] / (world[:, 3:4] + 1e-8)
    return world.reshape(H, W, 3)


def _trim_pointcloud(
    pts: np.ndarray,
    use_dbscan: bool,
    dbscan_eps: float,
    dbscan_min_samples: int,
    percentile: float,
    max_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """De-noise a back-projected point cloud before OBB fitting.

    Mirrors the trimming render.py used: keep only the largest DBSCAN cluster
    (drops floaters / depth-edge bleed), then clip to a symmetric percentile box
    (drops the remaining extremes).  Points are randomly sub-sampled first so
    DBSCAN stays tractable on the ~1e6 pixels a depth map yields.
    """
    if pts.shape[0] > max_points:
        idx = rng.choice(pts.shape[0], max_points, replace=False)
        pts = pts[idx]

    if use_dbscan and pts.shape[0] >= dbscan_min_samples:
        keep = _filter_largest_dbscan_cluster(
            torch.from_numpy(pts).float(), eps=dbscan_eps,
            min_samples=dbscan_min_samples)
        pts = pts[keep.cpu().numpy()]

    if percentile > 0 and pts.shape[0] >= 4:
        lo, hi = _percentile_bounds(torch.from_numpy(pts).float(), percentile)
        lo = lo.numpy(); hi = hi.numpy()
        inside = np.all((pts >= lo) & (pts <= hi), axis=1)
        if inside.sum() >= 4:
            pts = pts[inside]
    return pts


def _class_bbox_to_obb(bbox: Dict) -> Dict:
    """Convert a render.py ``class_bboxes`` entry to the OBB dict used downstream."""
    center = np.asarray(bbox["center"], dtype=np.float64)
    axes = np.asarray(bbox["axes"], dtype=np.float64)   # rows = e1, e2, e3
    half = np.asarray(bbox["half_extents"], dtype=np.float64)
    R = axes.T
    obb = {
        "center": center,
        "R": R,
        "scale": 2.0 * half,
        "quat": quat_from_matrix(R),
    }
    if "num_gaussians" in bbox:
        obb["num_gaussians"] = bbox["num_gaussians"]
    return obb


def extract_state_obbs_from_gaussians(
    gaussians, views, pipeline, background, classifier, num_classes: int,
    num_semantic: int, render_params,
) -> Dict[int, Dict]:
    """Per-state OBBs using the same Gaussian-vote + DBSCAN path as render.py.

    This is the method that produced the tight boxes in step 3
    (``class_bboxes.json``).  Gaussians stay in the canonical state-0 pose, so
    this is appropriate for state 0; for state 1 use depth back-projection.
    """
    gaussian_labels, _ = classify_gaussians_from_render_votes(
        gaussians, views, render, pipeline, background, classifier, num_classes,
        opacity_threshold=render_params.bbox_opacity_threshold,
        min_vote_ratio=render_params.bbox_min_vote_ratio,
        depth_aware=render_params.bbox_depth_aware,
    )
    class_bboxes = compute_class_bboxes(
        gaussians, gaussian_labels,
        min_gaussians=render_params.bbox_min_gaussians,
        opacity_threshold=render_params.bbox_opacity_threshold,
        percentile=render_params.bbox_percentile,
        use_dbscan=render_params.bbox_use_dbscan,
        dbscan_eps=render_params.bbox_dbscan_eps,
        dbscan_min_samples=render_params.bbox_dbscan_min_samples,
    )
    if not render_params.bbox_skip_align_pca:
        class_bboxes = align_bboxes_to_bestfit(
            class_bboxes, gaussians.get_xyz.detach(), gaussian_labels,
        )

    obbs: Dict[int, Dict] = {}
    for cid, bbox in class_bboxes.items():
        if cid <= 0 or cid >= num_semantic:
            continue
        if "center" not in bbox or "axes" not in bbox:
            continue
        obbs[cid] = _class_bbox_to_obb(bbox)
    return obbs


def _resize_label_map(labels, width: int, height: int, device):
    if labels.shape == (height, width):
        return labels
    import cv2
    labels_np = cv2.resize(
        labels.cpu().numpy().astype(np.int32),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    return torch.from_numpy(labels_np).to(device)


def _labels_for_depth_view(
    view, depth: torch.Tensor, device, label_source: str,
    gaussians, pipeline, background, classifier,
) -> Optional[torch.Tensor]:
    """Per-pixel class labels for depth back-projection."""
    if label_source == "render":
        view = view.to(device)
        rendering_obj = render(view, gaussians, pipeline, background)["render_seg"]
        labels = classifier(rendering_obj).argmax(dim=0)
        return _resize_label_map(labels, view.image_width, view.image_height, device)

    if getattr(view, "objects", None) is None:
        return None
    labels = view.objects.to(device)
    return _resize_label_map(labels, view.image_width, view.image_height, device)


def extract_state_obbs_from_depth(
    views, source_path: str, num_classes: int, min_points: int = 200,
    depth_max: float = 1e3, use_dbscan: bool = True, dbscan_eps: float = 0.05,
    dbscan_min_samples: int = 50, percentile: float = 2.0, max_points: int = 60000,
    label_source: str = "render",
    gaussians=None, classifier=None, pipeline=None, background=None,
) -> Dict[int, Dict]:
    """Build per-class OBBs by aggregating GT-depth points for one articulation state.

    For state 1 the Gaussians are still in the state-0 pose, so we back-project
    GT depth instead.  Labels come from the rendered classifier prediction by
    default (``label_source='render'``), matching the Gaussian-vote philosophy;
    set ``label_source='mask'`` to use the associated mask PNGs instead.
    """
    if label_source == "render" and any(x is None for x in (gaussians, classifier, pipeline, background)):
        raise ValueError("label_source='render' requires gaussians, classifier, pipeline, background")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    per_class_pts: Dict[int, List[np.ndarray]] = {c: [] for c in range(1, num_classes)}
    rng = np.random.default_rng(0)

    for view in views:
        depth_path = _depth_path_for_view(source_path, view.image_name)
        if depth_path is None:
            continue
        view_dev = view.to(device)
        depth_np = _load_depth(depth_path, view_dev.image_width, view_dev.image_height)
        if depth_np is None:
            continue
        depth = torch.from_numpy(depth_np).to(device)
        labels = _labels_for_depth_view(
            view_dev, depth, device, label_source,
            gaussians, pipeline, background, classifier,
        )
        if labels is None:
            continue

        valid = (depth > 0) & (depth < depth_max)
        world = unproject_depth_to_world(depth, view_dev)  # (H, W, 3)
        for c in range(1, num_classes):
            sel = valid & (labels == c)
            if sel.any():
                per_class_pts[c].append(world[sel].detach().cpu().numpy())

    obbs: Dict[int, Dict] = {}
    for c, chunks in per_class_pts.items():
        if not chunks:
            continue
        pts = np.concatenate(chunks, axis=0)
        if pts.shape[0] < min_points:
            continue
        raw_count = int(pts.shape[0])
        pts = _trim_pointcloud(
            pts, use_dbscan, dbscan_eps, dbscan_min_samples, percentile,
            max_points, rng)
        if pts.shape[0] < 4:
            continue
        obb = obb_from_points(pts)
        if obb is not None:
            obb["num_points"] = int(pts.shape[0])
            obb["num_points_raw"] = raw_count
            obbs[c] = obb
    return obbs


def _filter_views_by_state(views, state: int):
    prefix = "s{}_".format(state)
    return [v for v in views if v.image_name.startswith(prefix)]


def _obb_to_json(obb: Dict, name: Optional[str] = None) -> Dict:
    entry = {
        "center": np.asarray(obb["center"]).tolist(),
        "R": np.asarray(obb["R"]).tolist(),
        "scale": np.asarray(obb["scale"]).tolist(),
        "quat": np.asarray(obb["quat"]).tolist(),
    }
    if "num_points" in obb:
        entry["num_points"] = obb["num_points"]
    if name is not None:
        entry["name"] = name
    return entry


# =============================================================================
# Section 3.  Closed-form joint initialisation (state 0 -> state 1)
# =============================================================================

def init_joint_from_obbs(
    obb0: Dict, obb1: Dict,
    theta_thresh_deg: float = 5.0,
    trans_thresh: float = 0.03,
) -> Dict:
    """Closed-form articulation parameters from a part's two OBBs.

    Let (c1, R1) be the state-0 box (R columns = basis e1,e2,e3) and (c2, R2)
    the state-1 box (axes matched to R1 first).  Then:

        dR    = R2 R1^T                         (relative rotation, world)
        dT    = c2 - dR c1                       (so x2 = dR x1 + dT)
        theta = arccos((trace(dR) - 1) / 2)

    Joint type:
        theta < theta_thresh and |dT| < trans_thresh  -> static
        theta < theta_thresh                           -> prismatic
        otherwise                                      -> revolute

    Axis (revolute): eigenvector of dR for eigenvalue 1, snapped to the closest
    box basis vector  k* = argmax_k |e_k . axis|.

    Offset (revolute): the hinge is a fixed point o of x -> dR x + dT, i.e.
    (I - dR) o = dT.  (I - dR) is singular along the axis, so we solve only in
    the plane spanned by the two non-axis basis vectors (e_i, e_j):
        A = [[e_i.(I-dR)e_i, e_i.(I-dR)e_j],
             [e_j.(I-dR)e_i, e_j.(I-dR)e_j]]
        b = [e_i.dT, e_j.dT]
        (v_i, v_j) = A^{-1} b
    The offset along the axis e_k is fixed to 0.  Joint origin (world) =
    v_i e_i + v_j e_j.
    """
    c1 = np.asarray(obb0["center"], dtype=np.float64)
    R1 = np.asarray(obb0["R"], dtype=np.float64)
    scale1 = np.asarray(obb0["scale"], dtype=np.float64)
    c2 = np.asarray(obb1["center"], dtype=np.float64)
    R2 = np.asarray(obb1["R"], dtype=np.float64)
    scale2 = np.asarray(obb1["scale"], dtype=np.float64)

    # Resolve PCA sign/permutation ambiguity of R2 against R1.
    R2, scale2 = match_axes(R1, R2, scale1, scale2)

    dR = R2 @ R1.T
    dT = c2 - dR @ c1
    axis_free, theta = axis_angle_from_matrix(dR)
    theta_deg = float(np.degrees(theta))
    dT_norm = float(np.linalg.norm(dT))

    # Heuristic: if the physical extents changed drastically (e.g. > 1.5x), the PCA
    # axes are unreliable due to severe occlusion changes (e.g. a drawer opening
    # and revealing its sides). In this case, if it moved significantly, it's
    # almost certainly a prismatic joint, so we override the noisy PCA rotation.
    scale_ratio = np.maximum(scale1 / scale2, scale2 / scale1)
    if np.max(scale_ratio) > 1.5 and dT_norm > trans_thresh:
        dR = np.eye(3)
        theta = 0.0
        theta_deg = 0.0
        axis_free = np.array([1.0, 0.0, 0.0]) # fallback axis
        dT = c2 - c1

    result: Dict = {
        "dR": dR.tolist(),
        "dT": dT.tolist(),
        "theta_rad": theta,
        "theta_deg": theta_deg,
        "dT_norm": dT_norm,
        "axis_eig": axis_free.tolist(),
        "center0": c1.tolist(),
        "center1": c2.tolist(),
    }

    if theta_deg < theta_thresh_deg:
        if dT_norm < trans_thresh:
            result["joint_type"] = "static"
            result["axis"] = [0.0, 0.0, 0.0]
            result["magnitude"] = 0.0
            return result
        # Prismatic: translation direction snapped to the closest box axis.
        basis = [R1[:, k] for k in range(3)]
        dT_dir = dT / (dT_norm + 1e-12)
        k_star = int(np.argmax([abs(np.dot(basis[k], dT_dir)) for k in range(3)]))
        axis = basis[k_star] * np.sign(np.dot(basis[k_star], dT_dir) or 1.0)
        result["joint_type"] = "prismatic"
        result["axis"] = axis.tolist()
        result["axis_index"] = k_star
        result["magnitude"] = float(np.dot(dT, axis))     # signed travel along axis
        return result

    # Revolute: snap axis to the closest box basis vector.
    basis = [R1[:, k] for k in range(3)]
    k_star = int(np.argmax([abs(np.dot(basis[k], axis_free)) for k in range(3)]))
    e_k = basis[k_star] * np.sign(np.dot(basis[k_star], axis_free) or 1.0)
    others = [k for k in range(3) if k != k_star]
    e_i, e_j = basis[others[0]], basis[others[1]]

    ImR = np.eye(3) - dR
    A = np.array([
        [e_i @ (ImR @ e_i), e_i @ (ImR @ e_j)],
        [e_j @ (ImR @ e_i), e_j @ (ImR @ e_j)],
    ])
    b = np.array([e_i @ dT, e_j @ dT])
    try:
        v = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        v = np.linalg.lstsq(A, b, rcond=None)[0]
    v_i, v_j = float(v[0]), float(v[1])

    joint_origin = v_i * e_i + v_j * e_j               # world point on hinge axis
    offset_from_center = joint_origin - c1

    result["joint_type"] = "revolute"
    result["axis"] = e_k.tolist()
    result["axis_index"] = k_star
    result["magnitude"] = theta                        # rotation magnitude (rad)
    result["offset_coords"] = {
        "e_i_index": others[0], "v_i": v_i,
        "e_j_index": others[1], "v_j": v_j,
    }
    result["joint_origin"] = joint_origin.tolist()
    result["offset_from_center"] = offset_from_center.tolist()
    return result


# =============================================================================
# Section 4.  Bounding-box extraction borrowed by render.py (Gaussian votes)
# =============================================================================

def compute_and_save_class_bboxes(
    gaussians, views, pipeline, background, classifier, num_classes,
    source_path: str, output_json: str, render_params,
) -> Dict[int, Dict]:
    """Gaussian-vote OBB extraction (moved out of render.py).

    render.py imports this so it can stay a pure renderer.  Behaviour matches
    the original render_bbox_set extraction stage exactly.
    """
    gaussian_labels, _ = classify_gaussians_from_render_votes(
        gaussians, views, render, pipeline, background, classifier, num_classes,
        opacity_threshold=render_params.bbox_opacity_threshold,
        min_vote_ratio=render_params.bbox_min_vote_ratio,
        depth_aware=render_params.bbox_depth_aware,
    )
    class_bboxes = compute_class_bboxes(
        gaussians, gaussian_labels,
        min_gaussians=render_params.bbox_min_gaussians,
        opacity_threshold=render_params.bbox_opacity_threshold,
        percentile=render_params.bbox_percentile,
        use_dbscan=render_params.bbox_use_dbscan,
        dbscan_eps=render_params.bbox_dbscan_eps,
        dbscan_min_samples=render_params.bbox_dbscan_min_samples,
    )
    if not render_params.bbox_skip_align_pca:
        class_bboxes = align_bboxes_to_bestfit(
            class_bboxes, gaussians.get_xyz.detach(), gaussian_labels,
        )
    class_names = load_class_names(source_path)
    save_class_bboxes(class_bboxes, output_json, class_names=class_names)
    return class_bboxes


# =============================================================================
# Section 5.  Differentiable refinement
# =============================================================================

class PartTransform(torch.nn.Module):
    """Learnable rigid articulation transform for one moving part.

    Revolute : x' = o + R(axis, theta) (x - o),  o = v_i e_i + v_j e_j
    Prismatic: x' = x + t * axis
    """

    def __init__(self, init: Dict, device, refine_axis: bool = False):
        super().__init__()
        self.joint_type = init["joint_type"]
        self.refine_axis = refine_axis
        axis = torch.tensor(init["axis"], dtype=torch.float32, device=device)
        self.register_buffer("axis_fixed", axis)
        if refine_axis:
            self.axis_param = torch.nn.Parameter(axis.clone())

        if self.joint_type == "revolute":
            self.theta = torch.nn.Parameter(
                torch.tensor(float(init["magnitude"]), dtype=torch.float32, device=device))
            oc = init.get("offset_coords", {})
            self.v_i = torch.nn.Parameter(
                torch.tensor(float(oc.get("v_i", 0.0)), dtype=torch.float32, device=device))
            self.v_j = torch.nn.Parameter(
                torch.tensor(float(oc.get("v_j", 0.0)), dtype=torch.float32, device=device))
            R1 = torch.tensor(init["R1"], dtype=torch.float32, device=device)
            ei = R1[:, oc.get("e_i_index", 0)]
            ej = R1[:, oc.get("e_j_index", 1)]
            self.register_buffer("e_i", ei)
            self.register_buffer("e_j", ej)
        elif self.joint_type == "prismatic":
            self.t = torch.nn.Parameter(
                torch.tensor(float(init["magnitude"]), dtype=torch.float32, device=device))

    def axis(self) -> torch.Tensor:
        a = self.axis_param if self.refine_axis else self.axis_fixed
        return a / (a.norm() + 1e-12)

    def origin(self) -> torch.Tensor:
        return self.v_i * self.e_i + self.v_j * self.e_j

    def apply(self, xyz: torch.Tensor, rot: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform a part's Gaussian centres and orientations."""
        if self.joint_type == "static":
            return xyz, rot
        if self.joint_type == "prismatic":
            return xyz + self.t * self.axis(), rot
        # revolute
        R = rodrigues_torch(self.axis(), self.theta)
        o = self.origin()
        new_xyz = (xyz - o) @ R.T + o
        q_delta = quat_from_axis_angle_torch(self.axis(), self.theta)
        new_rot = quat_mul(q_delta.unsqueeze(0).expand_as(rot), rot)
        return new_xyz, new_rot


def refine_articulation(
    gaussians, classifier, pipeline, background, source_path: str,
    train_views, num_classes: int, init_params: Dict[int, Dict],
    n_iters: int = 300, lr: float = 1e-2, lambda_depth: float = 1.0,
    refine_axis: bool = False, target_state: int = 1,
    depth_max: float = 100.0,
) -> Dict[int, Dict]:
    """Refine per-part (theta, axis, offset) by rendering transformed Gaussians
    against GT RGB + depth of the target state.

    NOTE: the PartnetVideo depth maps store a large sentinel (1e10) for
    background/sky.  We therefore treat depth as valid only where
    ``0 < depth < depth_max`` and supervise RGB only on the GT foreground mask,
    otherwise the loss is dominated by the sentinel and is meaningless.
    """
    device = gaussians.get_xyz.device

    # Which part does each Gaussian belong to (votes on canonical state-0 views)?
    state0_views = _filter_views_by_state(train_views, 0) or train_views
    gaussian_labels, _ = classify_gaussians_from_render_votes(
        gaussians, state0_views, render, pipeline, background, classifier, num_classes,
        depth_aware=True,
    )

    part_modules: Dict[int, PartTransform] = {}
    part_masks: Dict[int, torch.Tensor] = {}
    params = []
    for cid, init in init_params.items():
        if init["joint_type"] == "static":
            continue
        mask = (gaussian_labels == cid)
        if mask.sum() == 0:
            continue
        mod = PartTransform(init, device, refine_axis=refine_axis).to(device)
        part_modules[cid] = mod
        part_masks[cid] = mask
        params += list(mod.parameters())

    if not params:
        print("[refine] No movable parts with Gaussians; nothing to refine.")
        return init_params

    optimizer = torch.optim.Adam(params, lr=lr)
    target_views = _filter_views_by_state(train_views, target_state)
    if not target_views:
        print(f"[refine] No views for target state {target_state}; skipping refine.")
        return init_params

    base_xyz = gaussians.get_xyz.detach()
    base_rot = gaussians.get_rotation.detach()

    rng = np.random.default_rng(0)
    for it in range(n_iters):
        view = target_views[int(rng.integers(len(target_views)))].to(device)

        new_xyz = base_xyz.clone()
        new_rot = base_rot.clone()
        for cid, mod in part_modules.items():
            m = part_masks[cid]
            txyz, trot = mod.apply(base_xyz[m], base_rot[m])
            new_xyz[m] = txyz
            new_rot[m] = trot

        out = render(view, gaussians, pipeline, background,
                     override_xyz=new_xyz, override_rotation=new_rot,
                     render_depth=(lambda_depth > 0))
        pred_rgb = out["render"]
        gt_rgb = view.original_image[:3].to(device)

        # RGB supervised on the GT foreground (object) region only.
        fg = _foreground_mask(view, device)              # (H, W) bool or None
        if fg is not None and fg.any():
            rgb_err = torch.abs(pred_rgb - gt_rgb)        # (3, H, W)
            loss = rgb_err[:, fg].mean()
        else:
            loss = torch.abs(pred_rgb - gt_rgb).mean()

        if lambda_depth > 0:
            depth_path = _depth_path_for_view(source_path, view.image_name)
            if depth_path is not None:
                gt_depth = torch.from_numpy(
                    _load_depth(depth_path, view.image_width, view.image_height)).to(device)
                pred_depth = out["render_depth"][0]
                valid = (gt_depth > 0) & (gt_depth < depth_max)   # drop 1e10 sentinel
                if valid.any():
                    loss = loss + lambda_depth * torch.abs(
                        pred_depth[valid] - gt_depth[valid]).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (it + 1) % 25 == 0 or it == 0:
            print(f"[refine] iter {it + 1}/{n_iters}  loss={loss.item():.5f}")

    refined = {cid: dict(v) for cid, v in init_params.items()}
    for cid, mod in part_modules.items():
        entry = refined[cid]
        entry["refined"] = True
        entry["axis"] = mod.axis().detach().cpu().tolist()
        if mod.joint_type == "revolute":
            entry["magnitude"] = float(mod.theta.detach().cpu())
            entry["theta_rad"] = float(mod.theta.detach().cpu())
            entry["theta_deg"] = float(np.degrees(float(mod.theta.detach().cpu())))
            entry["joint_origin"] = mod.origin().detach().cpu().tolist()
            entry["offset_coords"] = {
                "e_i_index": entry["offset_coords"]["e_i_index"],
                "v_i": float(mod.v_i.detach().cpu()),
                "e_j_index": entry["offset_coords"]["e_j_index"],
                "v_j": float(mod.v_j.detach().cpu()),
            }
        elif mod.joint_type == "prismatic":
            entry["magnitude"] = float(mod.t.detach().cpu())
    return refined


# =============================================================================
# Section 5b.  Visualization (state0 -> state1 animation, boxes + joint axes)
# =============================================================================

# 8 OBB corners in BOX_EDGES winding order (matches utils.bbox_utils.aabb_corners)
_CORNER_SIGNS = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
], dtype=np.float64)


def _obb_corners_world(obb: Dict) -> np.ndarray:
    """8 world-space OBB corners from (center, R[cols=basis], scale[full sides])."""
    c = np.asarray(obb["center"], dtype=np.float64)
    R = np.asarray(obb["R"], dtype=np.float64)
    half = np.asarray(obb["scale"], dtype=np.float64) / 2.0
    return c + (_CORNER_SIGNS * half) @ R.T          # (8, 3)


def _rot_about_axis_np(axis: np.ndarray, theta: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def _transform_points_np(pts: np.ndarray, p: Dict, t: float) -> np.ndarray:
    """Apply a part's articulation at interpolation t in [0, 1] (numpy)."""
    jt = p["joint_type"]
    if jt == "static":
        return pts
    axis = np.asarray(p["axis"], dtype=np.float64)
    if jt == "prismatic":
        return pts + (float(p["magnitude"]) * t) * axis
    theta = float(p["magnitude"]) * t
    o = np.asarray(p["joint_origin"], dtype=np.float64)
    R = _rot_about_axis_np(axis, theta)
    return (pts - o) @ R.T + o


def _apply_params_t(base_xyz, base_rot, labels, params: Dict[int, Dict], t: float):
    """Transform the Gaussians of every moving part at interpolation t (torch)."""
    device = base_xyz.device
    new_xyz = base_xyz.clone()
    new_rot = base_rot.clone()
    for cid, p in params.items():
        if p["joint_type"] == "static":
            continue
        m = labels == cid
        if m.sum() == 0:
            continue
        axis = torch.tensor(p["axis"], dtype=torch.float32, device=device)
        if p["joint_type"] == "prismatic":
            new_xyz[m] = base_xyz[m] + (float(p["magnitude"]) * t) * axis
            continue
        theta = torch.tensor(float(p["magnitude"]) * t, dtype=torch.float32, device=device)
        o = torch.tensor(p["joint_origin"], dtype=torch.float32, device=device)
        R = rodrigues_torch(axis, theta)
        new_xyz[m] = (base_xyz[m] - o) @ R.T + o
        q_delta = quat_from_axis_angle_torch(axis, theta)
        new_rot[m] = quat_mul(q_delta.unsqueeze(0).expand_as(base_rot[m]), base_rot[m])
    return new_xyz, new_rot


def _draw_overlay(rgb: np.ndarray, params: Dict[int, Dict], obbs0: Dict[int, Dict],
                  view, t: float, tag: str) -> np.ndarray:
    """Draw transformed OBB edges + joint axis (revolute hinge / prismatic dir)."""
    import cv2
    from utils.bbox_utils import BOX_EDGES, project_world_points

    canvas = rgb.copy()
    device = view.world_view_transform.device

    def project(pts_np):
        pts_t = torch.tensor(pts_np, dtype=torch.float32, device=device)
        px, depth = project_world_points(pts_t, view)
        return px.cpu().numpy().astype(np.int32), depth.cpu().numpy()

    for cid, p in params.items():
        if cid not in obbs0:
            continue
        corners0 = _obb_corners_world(obbs0[cid])
        corners = _transform_points_np(corners0, p, t)
        px, depth = project(corners)
        color_rgb = id2rgb(int(cid))
        color = (int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2]))
        for i, j in BOX_EDGES:
            if depth[i] <= 0 or depth[j] <= 0:
                continue
            cv2.line(canvas, tuple(px[i]), tuple(px[j]), color, 2, cv2.LINE_AA)

        # Joint axis / hinge visualization.
        if p["joint_type"] in ("revolute", "prismatic"):
            axis = np.asarray(p["axis"], dtype=np.float64)
            L = float(np.max(obbs0[cid]["scale"])) * 0.6
            if p["joint_type"] == "revolute":
                origin = np.asarray(p["joint_origin"], dtype=np.float64)
            else:
                center_t = _transform_points_np(
                    np.asarray(obbs0[cid]["center"], dtype=np.float64)[None], p, t)[0]
                origin = center_t
            seg = np.stack([origin - L * axis, origin + L * axis], axis=0)
            spx, sdepth = project(seg)
            if sdepth[0] > 0 and sdepth[1] > 0:
                cv2.line(canvas, tuple(spx[0]), tuple(spx[1]), color, 2, cv2.LINE_AA)
            opx, odepth = project(origin[None])
            if odepth[0] > 0:
                # Joint-origin marker shares the box colour (with a thin outline
                # so it stays visible against same-coloured edges).
                cv2.circle(canvas, tuple(opx[0]), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, tuple(opx[0]), 5, color, -1, cv2.LINE_AA)

        label = p.get("name", str(cid))
        theta_deg = p.get("theta_deg", 0.0) * t if p["joint_type"] == "revolute" else 0.0
        txt = f"{tag} | {label}: {p['joint_type']}"
        if p["joint_type"] == "revolute":
            txt += f" {theta_deg:.1f}deg"
        elif p["joint_type"] == "prismatic":
            txt += f" {float(p['magnitude']) * t:.3f}"
        cv2.putText(canvas, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def visualize_articulation(
    gaussians, classifier, pipeline, background, train_views, num_classes,
    out_dir: str, obbs0: Dict[int, Dict], params_by_tag: Dict[str, Dict[int, Dict]],
    n_frames: int = 60, fps: int = 20, cam_state: int = 0, cam_index: int = 0,
):
    """Render an mp4 per parameter set animating state0 -> state1 from one view,
    overlaying each part's transformed 3D box and joint axis.
    """
    import cv2

    device = gaussians.get_xyz.device
    s0_views = _filter_views_by_state(train_views, 0) or train_views
    print("[viz] assigning Gaussians to parts via render votes...")
    labels, _ = classify_gaussians_from_render_votes(
        gaussians, s0_views, render, pipeline, background, classifier, num_classes,
        depth_aware=True)

    base_xyz = gaussians.get_xyz.detach()
    base_rot = gaussians.get_rotation.detach()

    cam_views = _filter_views_by_state(train_views, cam_state) or train_views
    view = cam_views[min(cam_index, len(cam_views) - 1)].to(device)
    H, W = view.image_height, view.image_width

    # ping-pong t schedule: 0 -> 1 -> 0 so the motion loops smoothly.
    half = np.linspace(0.0, 1.0, n_frames)
    schedule = np.concatenate([half, half[::-1]])
    n_total = len(schedule)

    # Orbital camera path (one full revolution around the object over the clip),
    # at roughly the input cameras' distance, instead of a single static view.
    orbit_poses = generate_ellipse_path(cam_views, n_frames=n_total)
    trans, scale = view.trans, view.scale
    proj = view.projection_matrix

    def set_camera(i):
        pose = orbit_poses[i]
        wv = torch.tensor(
            getWorld2View2(pose[:3, :3].T, pose[:3, 3], trans, scale)
        ).transpose(0, 1).to(device)
        view.world_view_transform = wv
        view.full_proj_transform = (wv.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
        view.camera_center = wv.inverse()[3, :3]

    written = []
    for tag, params in params_by_tag.items():
        params = {int(k): v for k, v in params.items()}
        out_path = os.path.join(out_dir, f"articulation_{tag}.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        for i, t in enumerate(schedule):
            set_camera(i)
            new_xyz, new_rot = _apply_params_t(base_xyz, base_rot, labels, params, float(t))
            with torch.no_grad():
                img = render(view, gaussians, pipeline, background,
                             override_xyz=new_xyz, override_rotation=new_rot)["render"]
            rgb = (torch.clamp(img, 0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            frame = _draw_overlay(rgb, params, obbs0, view, float(t), tag)
            writer.write(frame[..., ::-1])   # RGB -> BGR
        writer.release()
        written.append(out_path)
        print(f"[viz] wrote {out_path}")
    return written


# =============================================================================
# Section 6.  Driver
# =============================================================================

def run(dataset, pipeline, render_params, art):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(dataset.model_path, "articulation")
    os.makedirs(out_dir, exist_ok=True)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=render_params.iteration, shuffle=False)

    info = json.load(open(os.path.join(dataset.source_path, dataset.object_path, "info.json")))
    num_classes = info["num_mask"] + 1

    classifier = torch.nn.Conv2d(gaussians.num_objects, num_classes, kernel_size=1).to(device)
    classifier.load_state_dict(torch.load(os.path.join(
        dataset.model_path, "point_cloud", "iteration_" + str(scene.loaded_iter), "classifier.pth")))

    bg = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg, dtype=torch.float32, device=device)
    train_views = scene.getTrainCameras()
    class_names = load_class_names(dataset.source_path)

    # Semantic class count: only labels 1..N defined in classes.txt are valid parts.
    # Using num_classes (= num_mask+1) would include spurious orphan label IDs
    # that leak from mask association (e.g. a label 5 appearing in a handful of
    # views even though classes.txt defines only 3 semantic classes).
    num_semantic = len(class_names) + 1 if class_names else num_classes

    states = [int(s) for s in art.art_states.split(",") if s != ""]

    # ---- [viz] standalone: reuse the JSONs already on disk ------------------
    if art.art_stage == "viz":
        def _load_intkeys(fn):
            p = os.path.join(out_dir, fn)
            if not os.path.exists(p):
                return None
            return {int(k): v for k, v in json.load(open(p)).items()}

        obbs0 = _load_intkeys("obbs_state0.json")
        init_params = _load_intkeys("articulation_init.json")
        refined = _load_intkeys("articulation_refined.json")
        params_by_tag = {}
        if init_params:
            params_by_tag["init"] = init_params
        if refined:
            params_by_tag["refined"] = refined
        if obbs0 is None or not params_by_tag:
            print("[viz] missing obbs_state0.json / articulation_*.json; "
                  "run --art_stage all (or extract+init+refine) first.")
            return
        visualize_articulation(
            gaussians, classifier, pipeline, background, train_views, num_classes,
            out_dir, obbs0, params_by_tag,
            n_frames=art.art_viz_frames, fps=art.art_viz_fps,
            cam_state=art.art_viz_cam_state, cam_index=art.art_viz_cam_index)
        return

    # ---- [extract] per-state OBBs -------------------------------------------
    state_obbs: Dict[int, Dict[int, Dict]] = {}
    for s in states:
        sviews = _filter_views_by_state(train_views, s)
        if not sviews:
            print(f"[extract] no views for state {s}; skipping.")
            continue

        use_gaussian = (
            art.art_bbox_source == "gaussian"
            or (art.art_bbox_source == "hybrid" and s == 0)
        )
        if use_gaussian:
            print(f"[extract] state {s}: {len(sviews)} views -> Gaussian-vote OBBs "
                  f"(same DBSCAN/PCA path as render.py)...")
            obbs = extract_state_obbs_from_gaussians(
                gaussians, sviews, pipeline, background, classifier,
                num_classes, num_semantic, render_params)
        else:
            dbscan = render_params.bbox_use_dbscan if art.art_use_render_bbox_params else art.art_use_dbscan
            db_eps = render_params.bbox_dbscan_eps if art.art_use_render_bbox_params else art.art_dbscan_eps
            db_min = (render_params.bbox_dbscan_min_samples if art.art_use_render_bbox_params
                      else art.art_dbscan_min_samples)
            pct = render_params.bbox_percentile if art.art_use_render_bbox_params else art.art_percentile
            label_src = "mask" if art.art_bbox_source == "depth" else "render"
            print(f"[extract] state {s}: {len(sviews)} views -> GT depth OBBs "
                  f"(labels={label_src}, DBSCAN={'on' if dbscan else 'off'})...")
            obbs = extract_state_obbs_from_depth(
                sviews, dataset.source_path, num_semantic,
                min_points=art.art_min_points, depth_max=art.art_depth_max,
                use_dbscan=dbscan, dbscan_eps=db_eps,
                dbscan_min_samples=db_min, percentile=pct,
                max_points=art.art_max_points, label_source=label_src,
                gaussians=gaussians, classifier=classifier,
                pipeline=pipeline, background=background)

        state_obbs[s] = obbs
        json_obbs = {str(c): _obb_to_json(o, class_names.get(c)) for c, o in obbs.items()}
        with open(os.path.join(out_dir, f"obbs_state{s}.json"), "w") as f:
            json.dump(json_obbs, f, indent=2)
        print(f"[extract] state {s}: fitted {len(obbs)} OBBs -> obbs_state{s}.json")

    if art.art_stage == "extract":
        print("Done (extract only).")
        return

    # ---- [init] closed-form joints (state 0 -> state 1) ---------------------
    if 0 not in state_obbs or 1 not in state_obbs:
        print("[init] need both state 0 and state 1 OBBs; aborting init/refine.")
        return

    init_params: Dict[int, Dict] = {}
    for cid in sorted(set(state_obbs[0]) & set(state_obbs[1])):
        params = init_joint_from_obbs(
            state_obbs[0][cid], state_obbs[1][cid],
            theta_thresh_deg=art.art_theta_thresh_deg,
            trans_thresh=art.art_trans_thresh)
        params["R1"] = state_obbs[0][cid]["R"].tolist() \
            if isinstance(state_obbs[0][cid]["R"], np.ndarray) else state_obbs[0][cid]["R"]
        if cid in class_names:
            params["name"] = class_names[cid]
        init_params[cid] = params
        print(f"[init] class {cid} ({class_names.get(cid, '?')}): "
              f"{params['joint_type']}  theta={params['theta_deg']:.2f} deg  "
              f"|dT|={params['dT_norm']:.4f}")

    with open(os.path.join(out_dir, "articulation_init.json"), "w") as f:
        json.dump({str(c): v for c, v in init_params.items()}, f, indent=2)

    if art.art_stage == "init":
        print("Done (init only). -> articulation_init.json")
        return

    # ---- [refine] differentiable correction ---------------------------------
    refined = refine_articulation(
        gaussians, classifier, pipeline, background, dataset.source_path,
        train_views, num_classes, init_params,
        n_iters=art.art_refine_iters, lr=art.art_lr,
        lambda_depth=art.art_lambda_depth, refine_axis=art.art_refine_axis,
        target_state=art.art_target_state, depth_max=art.art_depth_max)

    with open(os.path.join(out_dir, "articulation_refined.json"), "w") as f:
        json.dump({str(c): v for c, v in refined.items()}, f, indent=2)
    print("Done. -> articulation_refined.json")

    # ---- [viz] state0 -> state1 animation with boxes + axes -----------------
    visualize_articulation(
        gaussians, classifier, pipeline, background, train_views, num_classes,
        out_dir, state_obbs[0],
        {"init": init_params, "refined": refined},
        n_frames=art.art_viz_frames, fps=art.art_viz_fps,
        cam_state=art.art_viz_cam_state, cam_index=art.art_viz_cam_index)


class ArticulationParams:
    """Extra command-line parameters specific to articulation."""

    def __init__(self, parser: ArgumentParser):
        g = parser.add_argument_group("Articulation Parameters")
        g.add_argument("--art_stage", default="all",
                       choices=["extract", "init", "refine", "viz", "all"],
                       help="Which articulation stage(s) to run.")
        g.add_argument("--art_states", default="0,1",
                       help="Comma-separated states to extract OBBs for.")
        g.add_argument("--art_target_state", default=1, type=int,
                       help="State used as supervision target during refine.")
        g.add_argument("--art_theta_thresh_deg", default=5.0, type=float,
                       help="Below this rotation magnitude a joint is prismatic/static.")
        g.add_argument("--art_trans_thresh", default=0.03, type=float,
                       help="Below this |dT| (with small theta) a joint is static.")
        g.add_argument("--art_min_points", default=200, type=int,
                       help="Minimum back-projected points to fit a part OBB.")
        g.add_argument("--art_depth_max", default=100.0, type=float,
                       help="Depth above this is treated as background sentinel (1e10).")
        g.add_argument("--art_bbox_source", default="hybrid",
                       choices=["hybrid", "gaussian", "depth"],
                       help="hybrid: Gaussian-vote for state 0, depth+render labels for state 1 "
                            "(recommended). gaussian: vote path for all states (state 1 boxes won't "
                            "move). depth: depth back-projection for all states.")
        g.add_argument("--art_use_render_bbox_params", action="store_true", default=True,
                       help="Use render.py bbox DBSCAN/percentile settings for depth extraction.")
        g.add_argument("--art_no_render_bbox_params", dest="art_use_render_bbox_params",
                       action="store_false",
                       help="Use --art_dbscan_* / --art_percentile instead of render params.")
        # OBB de-noising for depth back-projection (Gaussian path uses render_params).
        g.add_argument("--art_use_dbscan", action="store_true", default=True,
                       help="Keep only the largest DBSCAN cluster per part (depth path).")
        g.add_argument("--art_no_dbscan", dest="art_use_dbscan", action="store_false",
                       help="Disable DBSCAN trimming on depth path.")
        g.add_argument("--art_dbscan_eps", default=0.08, type=float)
        g.add_argument("--art_dbscan_min_samples", default=20, type=int)
        g.add_argument("--art_percentile", default=2.0, type=float,
                       help="Symmetric percentile clip applied after DBSCAN.")
        g.add_argument("--art_max_points", default=300000, type=int,
                       help="Random sub-sample cap before DBSCAN (keeps it tractable).")
        g.add_argument("--art_refine_iters", default=300, type=int)
        g.add_argument("--art_lr", default=1e-2, type=float)
        g.add_argument("--art_lambda_depth", default=1.0, type=float)
        g.add_argument("--art_refine_axis", action="store_true",
                       help="Also optimise the joint axis direction during refine.")
        g.add_argument("--art_viz_frames", default=60, type=int,
                       help="Frames for the 0->1 half of the animation.")
        g.add_argument("--art_viz_fps", default=20, type=int)
        g.add_argument("--art_viz_cam_state", default=0, type=int,
                       help="Which state's camera to render the animation from.")
        g.add_argument("--art_viz_cam_index", default=0, type=int,
                       help="Index of the camera within that state's train views.")

    def extract(self, args):
        from arguments import GroupParams
        group = GroupParams()
        for key in ["art_stage", "art_states", "art_target_state",
                    "art_theta_thresh_deg", "art_trans_thresh", "art_min_points",
                    "art_depth_max", "art_bbox_source", "art_use_render_bbox_params",
                    "art_use_dbscan", "art_dbscan_eps",
                    "art_dbscan_min_samples", "art_percentile", "art_max_points",
                    "art_refine_iters", "art_lr", "art_lambda_depth",
                    "art_refine_axis", "art_viz_frames", "art_viz_fps",
                    "art_viz_cam_state", "art_viz_cam_index"]:
            setattr(group, key, getattr(args, key))
        return group


if __name__ == "__main__":
    parser = ArgumentParser(description="Articulation estimation from per-state 3D bounding boxes")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    render_params = RenderParams(parser)
    art = ArticulationParams(parser)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    args.lift = False
    safe_state(args.quiet)
    run(model.extract(args), pipeline.extract(args), render_params.extract(args), art.extract(args))
