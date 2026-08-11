"""Build and read per-scene part/class query lists from joint_infos_vlm.json.

For PartnetVideo scenes (which have joint_infos.json with physics data but no
semantic names), create classes.txt manually before running get_raw_mask.py.
Example classes.txt for a table with drawers:
    drawer
    drawer 2
    drawer 3
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Optional


def humanize_part_name(name: str) -> str:
    """Convert snake_case part ids into natural-language queries."""
    text = name.replace("_", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def part_names_from_joint_infos_vlm(joint_infos_path: str, ignore_root: bool = False) -> List[str]:
    """Extract unique, disambiguated query names from joint_infos_vlm.json."""
    with open(joint_infos_path, encoding="utf-8") as f:
        entries = json.load(f)

    seen: dict[str, int] = {}
    queries: List[str] = []
    for entry in entries:
        parent = entry.get("parent", -1)
        if parent == -1 and ignore_root:
            continue  # skip

        base = humanize_part_name(entry["name"])
        count = seen.get(base, 0) + 1


        seen[base] = count
        if count == 1:
            queries.append(base)
        else:
            queries.append(f"{base} {count}")
    return queries


def write_classes_txt(class_names: List[str], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(class_names) + "\n")


def read_classes_txt(classes_path: str) -> List[str]:
    with open(classes_path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def ensure_classes_txt(
    scene_dir: str,
    joint_infos_filename: str = "joint_infos_vlm.json",
    classes_filename: str = "classes.txt",
    force: bool = False,
    ignore_root: bool = False,
) -> str:
    """Create classes.txt from joint_infos_vlm.json when missing or forced.

    Note: PartnetVideo datasets use joint_infos.json (physics data only, no
    semantic names) rather than joint_infos_vlm.json.  For those scenes you
    must write classes.txt by hand — one part query per line, e.g.:
        drawer
        drawer 2
        drawer 3
    """
    joint_infos_path = os.path.join(scene_dir, joint_infos_filename)
    classes_path = os.path.join(scene_dir, classes_filename)

    if not os.path.exists(joint_infos_path):
        # Check whether this looks like a PartnetVideo scene to give a
        # more actionable error message.
        pv_joint = os.path.join(scene_dir, "joint_infos.json")
        if os.path.exists(pv_joint):
            raise FileNotFoundError(
                f"Found joint_infos.json (PartnetVideo format) but not "
                f"{joint_infos_filename} at {scene_dir}.\n"
                "PartnetVideo joint_infos.json contains physics data only (no "
                "semantic names).  Create classes.txt manually — one part "
                "query per line — then re-run."
            )
        raise FileNotFoundError(
            f"Expected part metadata at {joint_infos_path}. "
            "Provide joint_infos_vlm.json or an existing classes.txt."
        )

    if force or not os.path.exists(classes_path):
        class_names = part_names_from_joint_infos_vlm(joint_infos_path, ignore_root=ignore_root)
        write_classes_txt(class_names, classes_path)

    return classes_path


def resolve_scene_classes(
    scene_dir: str,
    classes_filename: str = "classes.txt",
    joint_infos_filename: str = "joint_infos_vlm.json",
    force_regenerate: bool = False,
) -> List[str]:
    """Return query names, generating classes.txt from joint_infos_vlm when needed."""
    classes_path = os.path.join(scene_dir, classes_filename)
    if force_regenerate or not os.path.exists(classes_path):
        ensure_classes_txt(
            scene_dir,
            joint_infos_filename=joint_infos_filename,
            classes_filename=classes_filename,
            force=True,
        )
    return read_classes_txt(classes_path)
