#
# Copyright (C) 2024, Gaga
# Gaga research group, https://github.com/weijielyu/Gaga
# All rights reserved.

"""
usage for manual annotations:

DATASET_SUBDIR=partnet-video SEG_METHOD=manual \
VIDEOARTGS_ROOT=.../VideoArtGS/outputs \
  ./scripts/run_locateanything_pipeline.sh StorageFurniture_45622 --to-step 0
"""

import os
import cv2
import torch
import numpy as np
from typing import Dict, List, Optional
from argparse import ArgumentParser
from tqdm import tqdm
import json

from PIL import Image

from part_classes import resolve_scene_classes
from locateanything import LocateAnythingWorker

def get_n_different_colors(n: int) -> np.ndarray:
    np.random.seed(0)
    return np.random.randint(1, 256, (n, 3), dtype=np.uint8)

def visualize_mask(mask: np.ndarray) -> np.ndarray:
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    num_masks = np.max(mask)
    random_colors = get_n_different_colors(num_masks)
    for i in range(num_masks):
        color_mask[mask == i+1] = random_colors[i]
    return color_mask


def visualize_bbox_overlay(
    image_rgb: np.ndarray,
    ref_boxes: List[dict],
    class_names: List[str],
) -> np.ndarray:
    """Draw 2D bounding boxes and labels on top of the RGB image (BGR for cv2)."""
    canvas = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    for box in ref_boxes:
        class_idx = LocateAnythingWorker._class_id_for_label(box["label"], class_names)
        if class_idx is None:
            continue
        color = get_n_different_colors(len(class_names))[class_idx].tolist()
        x1 = int(max(0, round(box["x1"])))
        y1 = int(max(0, round(box["y1"])))
        x2 = int(max(0, round(box["x2"])))
        y2 = int(max(0, round(box["y2"])))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = box["label"]
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y1 - 4, th + 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 4, ty + baseline), color, -1)
        cv2.putText(canvas, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_bbox_json(ref_boxes: List[dict], class_names: List[str], output_path: str) -> None:
    """Write per-image 2D boxes as JSON next to the multiview rgb folders."""
    entries = []
    for box in ref_boxes:
        class_idx = LocateAnythingWorker._class_id_for_label(box["label"], class_names)
        if class_idx is None:
            continue
        entries.append({
            "class_id": class_idx + 1,
            "label": class_names[class_idx],
            "x1": float(box["x1"]),
            "y1": float(box["y1"]),
            "x2": float(box["x2"]),
            "y2": float(box["y2"]),
        })
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"boxes": entries}, f, indent=2)

def get_seg_model(config: Dict, seg_method: str, device: str):
    if seg_method == "sam":
        from segment_anything import sam_model_registry
        from automatic_mask_generator import SamAutomaticMaskGenerator
        sam = sam_model_registry[config['sam_encoder_version']](checkpoint=config['sam_checkpoint_path']).to(device=device)
        auto_sam = SamAutomaticMaskGenerator(sam,
                                            points_per_side=config['sam_num_points_per_side'],
                                            points_per_batch=config['sam_num_points_per_batch'],
                                            pred_iou_thresh=config['sam_pred_iou_threshold'])
        return auto_sam
    # else: # seg_method == "entityseg"
    elif seg_method == "entityseg":
        from detectron2.config import get_cfg
        from detectron2.projects.deeplab import add_deeplab_config
        from detectron2.projects.CropFormer.mask2former import add_maskformer2_config
        from detectron2.projects.CropFormer.demo_cropformer.predictor import VisualizationDemo

        def setup_cfg(config):
            # load config from file and command-line arguments
            cfg = get_cfg()
            add_deeplab_config(cfg)
            add_maskformer2_config(cfg)
            config_file = config['entityseg_config_file']
            cfg.merge_from_file(config_file)
            entityseg_checkpoint_path = ['MODEL.WEIGHTS', config['entityseg_checkpoint_path']]
            cfg.merge_from_list(entityseg_checkpoint_path)
            cfg.freeze()
            return cfg

        entityseg_cfg = setup_cfg(config)
        entityseg_demo = VisualizationDemo(entityseg_cfg)
        return entityseg_demo

    elif seg_method == "locateanything":
        worker = LocateAnythingWorker(
            model_path=config["model_path"],
            device=device,
            dtype=getattr(torch, config.get("dtype", "bfloat16")),
        )
        return worker

    # elif seg_method == "panopticseg":
    #     from detectron2.config import get_cfg
    #     from detectron2.projects.deeplab import add_deeplab_config
    #     from mask.Mask2Former.mask2former import add_maskformer2_config
    #     # from detectron2.projects.panoptic_deeplab import add_panoptic_deeplab_config
    #     # from detectron2.projects.CropFormer.demo_mask2former.predictor import VisualizationDemo
    #     from mask.Mask2Former.demo.predictor import VisualizationDemo
    #     def setup_cfg(config):
    #         # load config from file and command-line arguments
    #         cfg = get_cfg()
    #         add_deeplab_config(cfg)
    #         add_maskformer2_config(cfg)
    #         config_file = config['panopticseg_config_file']
    #         cfg.merge_from_file(config_file)
    #         panopticseg_checkpoint_path = ['MODEL.WEIGHTS', config['panopticseg_checkpoint_path']]
    #         cfg.merge_from_list(panopticseg_checkpoint_path)
    #         cfg.freeze()
    #         return cfg

    #     panopticseg_cfg = setup_cfg(config)
    #     panopticseg_demo = VisualizationDemo(panopticseg_cfg)

    #     return panopticseg_demo

    else:
        raise NotImplementedError

def get_sam_mask(auto_sam, image, confidence_threshold):
    mask_data = auto_sam.generate(image)

    pred_masks = mask_data['masks'].float()  # num masks * H * W
    pred_scores = mask_data['iou_preds']  # num masks * num masks

    # select by confidence threshold
    selected_indexes = (pred_scores >= confidence_threshold)
    selected_scores = pred_scores[selected_indexes]
    selected_masks  = pred_masks[selected_indexes]
    _, m_H, m_W = selected_masks.shape
    mask_id = np.zeros((m_H, m_W), dtype=np.uint8)

    # rank
    selected_scores, ranks = torch.sort(selected_scores)
    ranks = ranks + 1
    for index in ranks:
        mask_id[(selected_masks[index-1]==1).cpu().numpy()] = int(index)

    # Compress the masks
    mask_indices = np.unique(mask_id)
    cur_idx = 1
    output_mask = np.zeros((m_H, m_W), dtype=np.uint8)
    for idx in mask_indices:
        if idx == 0:
            continue
        mask = (mask_id == idx)
        if mask.sum() > 0 and (mask.sum() / selected_masks[idx-1].sum()) > 0.1:
            output_mask[mask] = cur_idx
            cur_idx += 1

    return output_mask

def get_entityseg_mask(seg_model, image, confidence_threshold):
    predictions = seg_model.run_on_image(image)
    pred_masks = predictions["instances"].pred_masks
    pred_scores = predictions["instances"].scores
    selected_indexes = (pred_scores >= confidence_threshold)
    selected_scores = pred_scores[selected_indexes]
    selected_masks  = pred_masks[selected_indexes]
    _, m_H, m_W = selected_masks.shape
    # print("m_H, m_W: ", m_H, m_W)
    mask_id = np.zeros((m_H, m_W), dtype=np.uint8)

    # rank
    selected_scores, ranks = torch.sort(selected_scores)
    ranks = ranks + 1
    for index in ranks:
        mask_id[(selected_masks[index-1]==1).cpu().numpy()] = int(index)

    return mask_id

def get_locateanything_result(
    worker: LocateAnythingWorker,
    image: Image.Image,
    class_names: List[str],
    generation_mode: str = "hybrid",
) -> tuple[List[dict], np.ndarray]:
    """Run LocateAnything once; return (2D ref boxes, mask-id image)."""
    return worker.detect_boxes_and_mask(
        image,
        class_names,
        generation_mode=generation_mode,
        verbose=False,
    )

# def get_panopticseg_mask(seg_model, image, confidence_threshold):
#     predictions, visualized_output = seg_model.run_on_image(image)
#     # print("predictions panoptic_seg: ", predictions["panoptic_seg"][0].shape)
#     # print("predictions instances: ", predictions["instances"])
#     # print("predictions sem_seg: ", predictions["sem_seg"])
#     # pred_masks = predictions["instances"].pred_masks
#     # pred_scores = predictions["instances"].scores
#     # selected_indexes = (pred_scores >= confidence_threshold)
#     # selected_scores = pred_scores[selected_indexes]
#     # selected_masks  = pred_masks[selected_indexes]
#     # _, m_H, m_W = selected_masks.shape
#     # print("m_H, m_W: ", m_H, m_W)
#     # mask_id = np.zeros((m_H, m_W), dtype=np.uint8)
#     mask_id = predictions["panoptic_seg"][0].cpu().numpy().astype(np.uint8)
#     return mask_id

def _run_mask_generation(
    image_folder: str,
    output_folder: str,
    vis_output_folder,
    seg_model,
    seg_method: str,
    config: dict,
    class_names,
    mask_prefix: str = "",
    bbox_output_folder: Optional[str] = None,
    vis_mode: str = "mask",
):
    """Generate masks for all images in image_folder, writing to output_folder.

    mask_prefix is prepended to each output stem, e.g. "s0_" for PartnetVideo
    state-0 images so that s0_0000.png and s1_0000.png can coexist.

    When bbox_output_folder is set (LocateAnything + PartnetVideo), per-image
    2D box JSON is written under multiview_static[_start]/{train,test}/bboxes/.

    vis_mode: "mask" = colored segmentation (legacy); "bbox" = RGB + 2D box overlay.
    """
    for image_name in tqdm(sorted(os.listdir(image_folder)),
                           desc=f"Generating masks{' [' + mask_prefix.rstrip('_') + ']' if mask_prefix else ''}"):
        image_path = os.path.join(image_folder, image_name)
        if not os.path.isfile(image_path):
            continue
        ref_boxes = None
        if seg_method == "sam":
            image = cv2.imread(image_path)
            mask = get_sam_mask(seg_model, image, config["confidence_threshold"])
        elif seg_method == "entityseg":
            from detectron2.data.detection_utils import read_image
            image = read_image(image_path, format="BGR")
            mask = get_entityseg_mask(seg_model, image, config["confidence_threshold"])
        elif seg_method == "locateanything":
            pil_image = Image.open(image_path).convert("RGB")
            ref_boxes, mask = get_locateanything_result(
                seg_model,
                pil_image,
                class_names,
                generation_mode=config.get("generation_mode", "hybrid"),
            )
            image = np.array(pil_image)
        else:
            raise NotImplementedError

        stem = mask_prefix + image_name.split(".")[0]
        cv2.imwrite(os.path.join(output_folder, stem + ".png"), mask)

        if bbox_output_folder is not None and ref_boxes is not None:
            os.makedirs(bbox_output_folder, exist_ok=True)
            save_bbox_json(ref_boxes, class_names,
                           os.path.join(bbox_output_folder, stem.split("_")[-1] + ".json"))

        if vis_output_folder is not None:
            if vis_mode == "bbox" and ref_boxes is not None:
                vis_img = visualize_bbox_overlay(image, ref_boxes, class_names)
            else:
                vis_img = visualize_mask(mask)
            cv2.imwrite(os.path.join(vis_output_folder, stem + ".png"), vis_img)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dataset_folder", "-d", default="/ssd1/wjlyu/Gaga/dataset", type=str)
    parser.add_argument("--scene", "-s", default="mipnerf360/room", type=str)
    parser.add_argument("--image", "-i", default="images", type=str,
                        help="Image subfolder (ignored for PartnetVideo and manual modes)")
    parser.add_argument("--seg_method", "-m", default="sam", type=str,
                        help="sam | entityseg | locateanything | manual")
    parser.add_argument("--visualize", "-v", action="store_true")
    parser.add_argument(
        "--vis_mode",
        choices=["mask", "bbox"],
        default=None,
        help="Visualization style when --visualize is set. "
             "'bbox' draws 2D boxes on the RGB image (default for locateanything); "
             "'mask' draws colored segmentation (legacy).",
    )
    parser.add_argument(
        "--save_multiview_bboxes",
        action="store_true",
        default=None,
        help="Write per-image 2D bbox JSON under multiview_static[_start]/{train,test}/bboxes/. "
             "Default on for locateanything on PartnetVideo-style layouts.",
    )
    parser.add_argument(
        "--no_save_multiview_bboxes",
        dest="save_multiview_bboxes",
        action="store_false",
        help="Do not write bbox JSON into multiview_static[_start] subfolders.",
    )
    parser.add_argument(
        "--force_classes",
        action="store_true",
        help="Regenerate classes.txt from joint_infos_vlm.json before inference.",
    )
    parser.add_argument(
        "--pv_state", type=int, default=-1,
        help="PartnetVideo only: -1=both states (default), 0=multiview_static, 1=multiview_static_start",
    )
    parser.add_argument(
        "--port", type=int, default=7860,
        help="Port for the manual annotation server (default: 7860). "
             "VS Code will auto-forward this to your browser.",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()

    vis_mode = args.vis_mode
    if vis_mode is None:
        vis_mode = "bbox" if args.seg_method == "locateanything" else "mask"

    save_multiview_bboxes = args.save_multiview_bboxes
    if save_multiview_bboxes is None:
        save_multiview_bboxes = args.seg_method == "locateanything"

    # make output folders
    output_folder = os.path.join(args.dataset_folder, args.scene, "raw_{}_mask".format(args.seg_method))
    os.makedirs(output_folder, exist_ok=True)
    vis_output_folder = None
    if args.visualize:
        vis_output_folder = os.path.join(args.dataset_folder, args.scene, "raw_{}_mask_vis".format(args.seg_method))
        os.makedirs(vis_output_folder, exist_ok=True)

    scene_dir = os.path.join(args.dataset_folder, args.scene)

    # PartnetVideo: auto-detect by presence of multiview_static/ subfolder.
    is_partnet_video = os.path.exists(os.path.join(scene_dir, "multiview_static"))

    # ── manual annotation mode ────────────────────────────────────────────
    # Skip model loading entirely; collect image paths and launch the web UI.
    if args.seg_method == "manual":
        from annotation_server import run_annotation_server

        # Try to load class names from classes.txt (optional for manual mode).
        classes_path = os.path.join(scene_dir, "classes.txt")
        if os.path.exists(classes_path):
            with open(classes_path, encoding="utf-8") as f:
                class_names = [line.strip() for line in f if line.strip()]
            print(f"Loaded {len(class_names)} classes from classes.txt:")
            for i, n in enumerate(class_names):
                print(f"  [{i+1}] {n}")
        else:
            class_names = ["object"]
            print("classes.txt not found — using single class 'object'. "
                  "Create classes.txt with one part name per line for multi-class annotation.")

        # Build flat list of (image_path, mask_name, display_name) pairs.
        image_pairs: List[Dict] = []

        if is_partnet_video:
            state_dirs = []
            if args.pv_state != 1:
                state_dirs.append(("s0_", os.path.join(scene_dir, "multiview_static")))
            if args.pv_state != 0:
                start_path = os.path.join(scene_dir, "multiview_static_start")
                if os.path.isdir(start_path):
                    state_dirs.append(("s1_", start_path))

            for state_pfx, state_root in state_dirs:
                for split_tag, split_subdir in [("tr_", "train/rgb"), ("te_", "test/rgb")]:
                    img_folder = os.path.join(state_root, split_subdir)
                    if not os.path.isdir(img_folder):
                        continue
                    for fname in sorted(os.listdir(img_folder)):
                        fpath = os.path.join(img_folder, fname)
                        if not os.path.isfile(fpath):
                            continue
                        stem = os.path.splitext(fname)[0]
                        mask_name = state_pfx + split_tag + stem
                        # e.g. "s0_tr_0000"
                        display_name = f"{(state_pfx + split_tag).rstrip('_')} | {stem}"
                        image_pairs.append({
                            "image_path":   fpath,
                            "mask_name":    mask_name,
                            "display_name": display_name,
                        })
        else:
            image_folder = os.path.join(scene_dir, args.image)
            assert os.path.exists(image_folder), f"Image folder not found: {image_folder}"
            for fname in sorted(os.listdir(image_folder)):
                fpath = os.path.join(image_folder, fname)
                if not os.path.isfile(fpath):
                    continue
                stem = os.path.splitext(fname)[0]
                image_pairs.append({
                    "image_path":   fpath,
                    "mask_name":    stem,
                    "display_name": stem,
                })

        if not image_pairs:
            raise RuntimeError(f"No images found for manual annotation under {scene_dir}")

        print(f"\nManual annotation: {len(image_pairs)} images → {output_folder}")
        run_annotation_server(
            image_pairs=image_pairs,
            class_names=class_names,
            output_folder=output_folder,
            port=args.port,
        )
        # run_annotation_server blocks until Ctrl-C; nothing to do after.
        import sys; sys.exit(0)

    # ── model-based modes (sam / entityseg / locateanything) ──────────────
    # load config
    config = json.load(open(os.path.join(os.path.dirname(__file__), 'config.json'), 'r'))[args.seg_method]

    class_names = None
    if args.seg_method == "locateanything":
        class_names = resolve_scene_classes(scene_dir, force_regenerate=args.force_classes)
        print(f"Using {len(class_names)} part queries from classes.txt:")
        for idx, name in enumerate(class_names):
            print(f"  [{idx + 1}] {name}")

    # load model
    print("Loading {} model...".format(args.seg_method))
    seg_model = get_seg_model(config, args.seg_method, device=device)

    if is_partnet_video:
        # Build list of (mask_prefix, image_folder) pairs to process.
        # Convention mirrors dataset_readers.py:
        #   multiview_static      / train/rgb → prefix s0_tr_
        #   multiview_static      / test/rgb  → prefix s0_te_
        #   multiview_static_start/ train/rgb → prefix s1_tr_
        #   multiview_static_start/ test/rgb  → prefix s1_te_
        state_dirs = []
        if args.pv_state != 1:
            state_dirs.append(("s0_", os.path.join(scene_dir, "multiview_static")))
        if args.pv_state != 0:
            start_path = os.path.join(scene_dir, "multiview_static_start")
            if os.path.isdir(start_path):
                state_dirs.append(("s1_", start_path))

        subdirs_to_process = []
        for state_pfx, state_root in state_dirs:
            for split_tag, split_subdir in [("tr_", "train/rgb"), ("te_", "test/rgb")]:
                img_folder = os.path.join(state_root, split_subdir)
                if os.path.isdir(img_folder):
                    subdirs_to_process.append((state_pfx + split_tag, img_folder))

        if not subdirs_to_process:
            raise RuntimeError(
                f"No image subfolders found under {scene_dir} for pv_state={args.pv_state}"
            )

        print(f"PartnetVideo dataset detected. Processing {len(subdirs_to_process)} split(s): "
              f"{[p for p, _ in subdirs_to_process]}")
        for mask_prefix, img_folder in subdirs_to_process:
            bbox_folder = None
            if save_multiview_bboxes and args.seg_method == "locateanything":
                # e.g. .../multiview_static/train/rgb -> .../multiview_static/train/bboxes
                bbox_folder = os.path.join(os.path.dirname(img_folder), "bboxes")
            _run_mask_generation(
                img_folder, output_folder, vis_output_folder,
                seg_model, args.seg_method, config, class_names,
                mask_prefix=mask_prefix,
                bbox_output_folder=bbox_folder,
                vis_mode=vis_mode,
            )
    else:
        # Standard dataset: flat image folder
        image_folder = os.path.join(scene_dir, args.image)
        assert os.path.exists(image_folder), f"Image folder not found: {image_folder}"
        _run_mask_generation(
            image_folder, output_folder, vis_output_folder,
            seg_model, args.seg_method, config, class_names,
            mask_prefix="",
            vis_mode=vis_mode,
        )