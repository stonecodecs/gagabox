# Copyright (C) 2023, Gaussian-Grouping
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco

import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud
from tqdm import tqdm

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    objects: np.array

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder, objects_folder):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        # elif intr.model=="PINHOLE":
        elif intr.model=="PINHOLE" or intr.model=="OPENCV":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path) if os.path.exists(image_path) else None
        object_path = os.path.join(objects_folder, image_name + '.png')
        objects = Image.open(object_path) if os.path.exists(object_path) else None
        objects = np.array(objects) if objects is not None else None

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                              image_path=image_path, image_name=image_name, width=width, height=height, objects=objects)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfo(path, images, eval, object_path, llffhold=8, n_views=100, random_init=False, train_split=False):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    object_dir = 'sam_mask' if object_path == None else object_path
    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), objects_folder=os.path.join(path, object_dir))
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    if train_split:
        assert eval, "Train split only makes sense when evaluating the model"
        assert "lerf_mask" in path, "Train split only makes sense when using the LERF-mask dataset"
    if eval:
        if train_split:
            train_dir = os.path.join(path, "images_train")
            train_names = sorted(os.listdir(train_dir))
            train_names = [train_name.split('.')[0] for train_name in train_names]
            train_cam_infos = []
            test_cam_infos = []
            for cam_info in cam_infos:
                if cam_info.image_name in train_names:
                    train_cam_infos.append(cam_info)
                else:
                    test_cam_infos.append(cam_info)
        # For replica
        elif "replica" in path:
            print("Using Replica dataset")
            train_cam_infos = []
            test_cam_infos = []
            for cam_info in cam_infos:
                if cam_info.image_name.startswith("train"):
                    train_cam_infos.append(cam_info)
                else:
                    assert cam_info.image_name.startswith("test"), "Image name not found in train or test split."
                    test_cam_infos.append(cam_info)
        # For ScanNet
        elif "scannet" in path:
            print("Using ScanNet dataset")
            train_cam_infos = []
            test_cam_infos = []
            train_split_txt = os.path.join(path, "train_split.txt")
            test_split_txt = os.path.join(path, "test_split.txt")
            with open(train_split_txt, "r") as f:
                train_names = f.read().splitlines()
            with open(test_split_txt, "r") as f:
                test_names = f.read().splitlines()
            for cam_info in cam_infos:
                if cam_info.image_name in train_names:
                    train_cam_infos.append(cam_info)
                else:
                    assert cam_info.image_name in test_names, "Image name not found in train or test split."
                    test_cam_infos.append(cam_info)
        else:
            train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
            test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]

            assert n_views == 100
            if n_views == 100:
                pass 
            elif n_views == 50:
                idx_sub = np.linspace(0, len(train_cam_infos)-1, round(len(train_cam_infos)*0.5)) # 50% views
                idx_sub = [round(i) for i in idx_sub]
                train_cam_infos = [train_cam_infos[i_sub] for i_sub in idx_sub]
            elif isinstance(n_views,int):
                idx_sub = np.linspace(0, len(train_cam_infos)-1, n_views) # 3views
                idx_sub = [round(i) for i in idx_sub]
                train_cam_infos = [train_cam_infos[i_sub] for i_sub in idx_sub]
                print(train_cam_infos)
            else:
                raise NotImplementedError
        print("Training images:     ", len(train_cam_infos))
        print("Testing images:     ", len(test_cam_infos))

    else:
        if train_split:
            train_dir = os.path.join(path, "images_train")
            train_names = sorted(os.listdir(train_dir))
            train_names = [train_name.split('.')[0] for train_name in train_names]
            train_cam_infos = []
            for cam_info in cam_infos:
                if cam_info.image_name in train_names:
                    train_cam_infos.append(cam_info)
            test_cam_infos = []
        else:
            train_cam_infos = cam_infos
            test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    if random_init:
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))
        
        ply_path = os.path.join(path, "sparse/0/points3D_randinit.ply")
        storePly(ply_path, xyz, SH2RGB(shs) * 255)

    else:
        ply_path = os.path.join(path, "sparse/0/points3D.ply")
        bin_path = os.path.join(path, "sparse/0/points3D.bin")
        txt_path = os.path.join(path, "sparse/0/points3D.txt")
        if not os.path.exists(ply_path):
            print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
            try:
                xyz, rgb, _ = read_points3D_binary(bin_path)
            except:
                xyz, rgb, _ = read_points3D_text(txt_path)
            storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png", objects_folder=None):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            if frame["file_path"].endswith(extension):
                cam_name = frame["file_path"]
            else:
                cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            object_path = os.path.join(objects_folder, image_name + '.png')
            objects = Image.open(object_path) if os.path.exists(object_path) else None
            objects = np.array(objects) if objects is not None else None  # should have same name

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            # image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")
            image = Image.fromarray(np.array(arr*255.0, dtype=np.uint8), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy 
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1], objects=objects))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, objects_folder=None, extension=".png", no_train_test_split=False):
    print("Reading Training Transforms")

    if objects_folder is not None:
        objects_folder = os.path.join(path, objects_folder)
    else:
        objects_folder = os.path.join(path, "locateanything_mask")

    if not no_train_test_split:
        train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension, objects_folder)
        print("Reading Test Transforms")
        test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension, objects_folder)
    else:
        train_cam_infos = readCamerasFromTransforms(path, "transforms.json", white_background, extension, objects_folder)
        test_cam_infos = []
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCamerasFromPartnetVideoSubdir(
    base_dir: str,
    transforms_file: str,
    state_prefix: str,
    objects_folder,
    white_background: bool,
    uid_offset: int = 0,
):
    """Read cameras from one PartnetVideo state subfolder (multiview_static or _start).

    Image names embed both the state and the train/test split so that stems
    never collide when both transforms_train.json and transforms_test.json
    cameras are combined (eval=False mode).

    Naming convention:
        multiview_static      / transforms_train.json → s0_tr_0000
        multiview_static      / transforms_test.json  → s0_te_0000
        multiview_static_start/ transforms_train.json → s1_tr_0000
        multiview_static_start/ transforms_test.json  → s1_te_0000

    Args:
        base_dir        : absolute path to the subfolder, e.g. .../multiview_static
        transforms_file : filename inside base_dir, e.g. "transforms_train.json"
        state_prefix    : state part of the prefix, e.g. "s0_" or "s1_"
        objects_folder  : path to associated-mask folder (or None during mask creation)
        white_background: composite RGBA onto white vs black
        uid_offset      : added to per-frame index to keep UIDs globally unique
    """
    json_path = os.path.join(base_dir, transforms_file)
    if not os.path.exists(json_path):
        return []

    with open(json_path) as f:
        contents = json.load(f)

    # Encode train vs test split in the prefix so stems stay unique after merge
    split_tag = "te_" if "test" in transforms_file else "tr_"
    full_prefix = state_prefix + split_tag   # e.g. "s0_tr_" or "s1_te_"

    cam_infos = []
    frames = sorted(contents["frames"], key=lambda x: x["file_path"])
    for idx, frame in enumerate(tqdm(frames, desc=f"Reading PartnetVideo [{full_prefix}]")):
        file_path = frame["file_path"]  # e.g. "train/rgb/0000"

        img_path = os.path.join(base_dir, file_path)
        if not os.path.exists(img_path):
            img_path = img_path + ".png"
        if not os.path.exists(img_path):
            print(f"  [warn] image not found: {img_path}")
            continue

        image = Image.open(img_path)
        width, height = image.size

        # Composite RGBA onto background (same logic as Blender reader)
        im_data = np.array(image.convert("RGBA"))
        bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])
        norm_data = im_data / 255.0
        arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
        image = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")

        # Per-frame intrinsics: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        K = np.array(frame["camera_intrinsics"])
        fx, fy = float(K[0, 0]), float(K[1, 1])
        FovX = 2.0 * np.arctan(width / (2.0 * fx))
        FovY = 2.0 * np.arctan(height / (2.0 * fy))

        # Extrinsics: c2w in OpenGL convention → COLMAP (flip Y and Z axes)
        c2w = np.array(frame["transform_matrix"])
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]

        stem = Path(file_path).stem          # "0000"
        image_name = full_prefix + stem      # e.g. "s0_tr_0000" or "s1_te_0000"

        # Load associated object mask (may be absent before lift step)
        objects = None
        if objects_folder is not None:
            obj_path = os.path.join(objects_folder, image_name + ".png")
            if os.path.exists(obj_path):
                objects = np.array(Image.open(obj_path))

        cam_infos.append(CameraInfo(
            uid=uid_offset + idx,
            R=R, T=T,
            FovY=FovY, FovX=FovX,
            image=image,
            image_path=img_path,
            image_name=image_name,
            width=width, height=height,
            objects=objects,
        ))

    return cam_infos


def readPartnetVideoInfo(path: str, white_background: bool, eval: bool,
                         object_path=None, pv_state: int = -1):
    """Load a PartnetVideo scene from multiview_static[_start]/ subfolders.

    Image names are prefixed to avoid stem collisions between states:
      multiview_static/train/rgb/0000.png  →  image_name "s0_0000"
      multiview_static_start/train/rgb/0000.png  →  image_name "s1_0000"

    Masks (raw and associated) must use the same prefixed names.

    Args:
        path         : scene root, e.g. .../data/partnet-video/Table_34610
        pv_state     : -1 = both states (default), 0 = static only, 1 = start only
        object_path  : name of associated-mask folder relative to path
                       (defaults to "locateanything_mask")
    """
    static_dir = os.path.join(path, "multiview_static")
    start_dir  = os.path.join(path, "multiview_static_start")

    objects_folder = os.path.join(path, object_path) if object_path else os.path.join(path, "locateanything_mask")

    train_cams = []
    test_cams  = []
    uid_counter = 0

    # State 0: multiview_static (canonical)
    if pv_state != 1:
        s0_train = readCamerasFromPartnetVideoSubdir(
            static_dir, "transforms_train.json", "s0_",
            objects_folder, white_background, uid_offset=uid_counter,
        )
        uid_counter += len(s0_train)
        s0_test = readCamerasFromPartnetVideoSubdir(
            static_dir, "transforms_test.json", "s0_",
            objects_folder, white_background, uid_offset=uid_counter,
        )
        uid_counter += len(s0_test)
        train_cams.extend(s0_train)
        test_cams.extend(s0_test)

    # State 1: multiview_static_start (alternate state)
    if pv_state != 0 and os.path.isdir(start_dir):
        s1_train = readCamerasFromPartnetVideoSubdir(
            start_dir, "transforms_train.json", "s1_",
            objects_folder, white_background, uid_offset=uid_counter,
        )
        uid_counter += len(s1_train)
        s1_test = readCamerasFromPartnetVideoSubdir(
            start_dir, "transforms_test.json", "s1_",
            objects_folder, white_background, uid_offset=uid_counter,
        )
        uid_counter += len(s1_test)
        train_cams.extend(s1_train)
        test_cams.extend(s1_test)

    state_desc = {-1: "both", 0: "static only", 1: "start only"}.get(pv_state, str(pv_state))
    print(f"PartnetVideo [{state_desc}]: {len(train_cams)} train + {len(test_cams)} test cameras")

    if not eval:
        train_cams.extend(test_cams)
        test_cams = []

    if not train_cams:
        raise RuntimeError(f"No cameras loaded from {path}. Check multiview_static/ layout.")

    nerf_normalization = getNerfppNorm(train_cams)

    # Point cloud: prefer scene root, fall back to multiview_static subfolder
    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        ply_path = os.path.join(static_dir, "points3d.ply")

    try:
        pcd = fetchPly(ply_path)
    except Exception:
        pcd = None

    return SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cams,
        test_cameras=test_cams,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
    )


sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender": readNerfSyntheticInfo,
    "PartnetVideo": readPartnetVideoInfo,
}