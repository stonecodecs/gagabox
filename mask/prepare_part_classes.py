#!/usr/bin/env python3
"""Generate classes.txt part queries from joint_infos_vlm.json for a scene."""

from argparse import ArgumentParser
import os

from part_classes import ensure_classes_txt, read_classes_txt

# usage:
# python prepare_part_classes.py --dataset_folder ./data/videoartgs/sapien --scene 8961 --force --ignore_root

# for all scenes:
# 

if __name__ == "__main__":
    parser = ArgumentParser(description="Build classes.txt from joint_infos_vlm.json")
    parser.add_argument("--dataset_folder", "-d", required=True, type=str)
    parser.add_argument("--scene", "-s", required=True, type=str)
    parser.add_argument("--force", action="store_true", help="Overwrite existing classes.txt")
    parser.add_argument("--ignore_root", action="store_true", help="Ignore root object to avoid total object bbox/multi-assignment")
    args = parser.parse_args()

    scene_dir = os.path.join(args.dataset_folder, args.scene)
    classes_path = ensure_classes_txt(scene_dir, force=args.force, ignore_root=args.ignore_root)
    class_names = read_classes_txt(classes_path)

    print(f"Wrote {classes_path}")
    for idx, name in enumerate(class_names):
        print(f"  [{idx + 1}] {name}")
