#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
import torch
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud
import random
import re

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    cx: np.array
    cy: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    gt_mask: dict
    sentence: list
    category: list
    sam_mask: np.array = None  # SAM mask for instance learning
    mask_feat: np.array = None  # CLIP feature for language-based querying
    world_view_transform: np.array = None  # World to view transformation matrix
    full_proj_transform: np.array = None  # Full projection transformation matrix
    camera_center: np.array = None  # Camera center position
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

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder, mask_type="gt_mask"):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        # sys.stdout.write('\r')
        # the exact output you're looking for:
        # sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        # sys.stdout.flush()

        extr = cam_extrinsics[key]
        match = re.search(r'\d+', extr.name)
        number = int(match.group(0))
        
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
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"
        parent_folder = Path(images_folder).parent
        mask_name=extr.name.replace('.jpg', '')
        gt_mask_folder = os.path.join(parent_folder, mask_type)
        if len(mask_name)==2:
           mask_name=int(mask_name)
           mask_name=f"frame_{mask_name:05d}"
        if os.path.exists(os.path.join(parent_folder, 'json')):
            json_folder = os.path.join(parent_folder, 'json/train_json', mask_name + '.json') if os.path.exists(os.path.join(parent_folder, 'json/train_json', mask_name + '.json')) else os.path.join(parent_folder, 'json/test_json', mask_name + '.json')
        else:
            json_folder = os.path.join(parent_folder, 'train_json', mask_name + '.json') if os.path.exists(os.path.join(parent_folder, 'json/train_json', mask_name + '.json')) else os.path.join(parent_folder, 'test_json', mask_name + '.json')
        with open(json_folder, 'r') as f:
            json_data = json.load(f)
            #print(json_data)
  
        mask_sentence=[]
        for object in json_data['object']:
            for i in range(len(object['sentence'])):
                mask_sentence.append([os.path.join(gt_mask_folder, object['segmentation']), object['sentence'][i],object['category']])
        random.shuffle(mask_sentence)
        mask_sentence_array = np.array(mask_sentence)
        unique_paths = list(set(mask_sentence_array[:, 0])) 
        
        # Load gt_mask images and immediately close files
        gt_mask = {}
        for path in unique_paths:
            # Convert numpy string to Python string if needed
            path_str = str(path)
            key = path_str.split('/')[-1].split('_')[0].replace('.png', '')
            if os.path.exists(path_str):
                with Image.open(path_str) as mask_img:
                    gt_mask[key] = mask_img.copy()
            else:
                # If mask file doesn't exist, create an empty (black) mask
                # Use the image dimensions (width, height) to create a black mask
                empty_mask = Image.new('L', (width, height), 0)  # 'L' mode = grayscale, 0 = black
                gt_mask[key] = empty_mask
                # print(f"Warning: Mask file not found: {path_str}. Using empty (black) mask.")
        sentence=[path[1] for path in mask_sentence]
        category=[path[2] for path in mask_sentence]

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]

        # Load image and immediately close the file
        with Image.open(image_path) as img:
            image = img.copy()  # Create a copy to ensure file is closed
        
        # Load SAM mask and CLIP features for instance learning (OpenGaussian format)
        mask_seg_path = os.path.join(images_folder[:-6], "language_features", image_name + "_s.npy")
        mask_feat_path = os.path.join(images_folder[:-6], "language_features", image_name + "_f.npy")
        
        if os.path.exists(mask_seg_path):
            sam_mask = np.load(mask_seg_path)  # [level=4, H, W]
            sam_mask = torch.from_numpy(sam_mask)
        else:
            sam_mask = None

        mask_feat = None
            
        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, cx=width/2, cy=height/2, 
                              image=image, image_path=image_path, image_name=image_name, 
                              width=width, height=height, gt_mask=gt_mask, sentence=sentence, 
                              category=category, sam_mask=sam_mask, mask_feat=mask_feat)
        cam_infos.append(cam_info)
    # sys.stdout.write('\n')
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    if {'red', 'green', 'blue'}.issubset(vertices.data.dtype.names):
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    else:
        colors = np.random.rand(positions.shape[0], 3)
    if {'nx', 'ny', 'nz'}.issubset(vertices.data.dtype.names):
        normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    else:
        normals = np.random.rand(positions.shape[0], 3)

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

data_dict={
    'ramen':[6,24,60,65,81,119,128],
    'figurines':[83,97,146,179],
    'teatime':[2,25,43,107,129,140],
    'waldo_kitchen':[19,35,67,105,162],
}

def readColmapSceneInfo(path, images, eval, llffhold=8, mask_type="gt_mask"):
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
    data_key=path.split('/')[-1]
    # reading_dir_F = "language_feature" if language_feature == None else language_feature
    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), mask_type=mask_type)
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)
    test_indices=data_dict[data_key]
    #import pdb; pdb.set_trace()
    train_cam_infos =[c for idx, c in enumerate(cam_infos) if int(c.image_name.split('_')[1]) not in test_indices ]
    test_cam_infos = [c for idx, c in enumerate(cam_infos) if int(c.image_name.split('_')[1]) in test_indices]
    nerf_normalization = getNerfppNorm(train_cam_infos)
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

def load_refersplat_annotations(cam_infos, json_dir, base_path, mask_type="gt_mask"):
    """Load ReferSplat annotations (sentence, category, gt_mask) for cameras."""
    updated_cam_infos = []
    gt_mask_folder = os.path.join(base_path, mask_type)
    
    for cam_info in cam_infos:
        # Convert image name to frame name format
        image_name_no_ext = Path(cam_info.image_name).stem
        frame_name = f"frame_{int(image_name_no_ext):05d}" if image_name_no_ext.isdigit() else image_name_no_ext
        json_path = os.path.join(json_dir, f"{frame_name}.json")
        
        if not os.path.exists(json_path):
            continue
        
        with open(json_path, 'r') as f:
            json_data = json.load(f)
        
        mask_sentence = []
        for obj in json_data['object']:
            mask_path = os.path.join(gt_mask_folder, obj['segmentation'])
            category_key = Path(obj['segmentation']).stem
            for sentence_text in obj['sentence']:
                mask_sentence.append([mask_path, sentence_text, category_key])
        if not mask_sentence:
            continue
        
        random.shuffle(mask_sentence)
        unique_paths = list(set([item[0] for item in mask_sentence]))
        
        # Load gt_mask images with unique category key (filename without extension)
        gt_mask = {}
        for mask_path in unique_paths:
            category_key = Path(mask_path).stem
            if os.path.exists(mask_path):
                gt_mask[category_key] = Image.open(mask_path).copy()
            else:
                # If mask file doesn't exist, create an empty (black) mask
                # Use the camera image dimensions (width, height) to create a black mask
                empty_mask = Image.new('L', (cam_info.width, cam_info.height), 0)  # 'L' mode = grayscale, 0 = black
                gt_mask[category_key] = empty_mask
                # print(f"Warning: Mask file not found: {mask_path}. Using empty (black) mask.")
        
        sentence = [item[1] for item in mask_sentence]
        category = [item[2] for item in mask_sentence]

        # Create updated CameraInfo with annotations
        updated_cam_info = CameraInfo(
            uid=cam_info.uid, R=cam_info.R, T=cam_info.T,
            FovY=cam_info.FovY, FovX=cam_info.FovX,
            cx=cam_info.cx, cy=cam_info.cy,
            image=cam_info.image, image_path=cam_info.image_path,
            image_name=cam_info.image_name, width=cam_info.width, height=cam_info.height,
            gt_mask=gt_mask, sentence=sentence, category=category,
            sam_mask=cam_info.sam_mask,
            mask_feat=cam_info.mask_feat
        )
        updated_cam_infos.append(updated_cam_info)
    
    return updated_cam_infos


def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png", mask_type="gt_mask"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        
        # Handle both camera_angle_x (Blender) and fl_x/fl_y (ScanNet)
        if "camera_angle_x" in contents:
            fovx = contents["camera_angle_x"]
            use_fov = True
        elif "fl_x" in contents:
            # ScanNet format with focal length
            fl_x = contents.get("fl_x")
            fl_y = contents.get("fl_y", fl_x)
            w = contents.get("w")
            h = contents.get("h")
            use_fov = False
        else:
            raise ValueError("transforms.json must contain either 'camera_angle_x' or 'fl_x'")
        
        # Get principal point (cx, cy)
        cx, cy = -1, -1
        if "cx" in contents:
            cx = contents["cx"]
            cy = contents["cy"]
        elif "h" in contents:
            cx = contents["w"] / 2
            cy = contents["h"] / 2

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            # sys.stdout.write('\r')
            # sys.stdout.write("Reading camera {}/{}".format(idx+1, len(frames)))
            # sys.stdout.flush()
            file_path = frame["file_path"]
            
            # For ScanNet data, replace 'color/' with 'images/' if images symlink exists
            if file_path.startswith("color/"):
                images_dir = os.path.join(path, "images")
                if os.path.exists(images_dir):
                    file_path = file_path.replace("color/", "images/", 1)
            
            if file_path.endswith(extension):
                cam_name = os.path.join(path, file_path)
            else:
                cam_name = os.path.join(path, file_path + extension)
            
            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = cam_name  # cam_name is already a full path
            image_name = Path(cam_name).stem
            
            # Load image and immediately close the file
            with Image.open(image_path) as img:
                im_data = np.array(img.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.uint8), "RGB")

            # Update principal point from frame if available
            frame_cx, frame_cy = cx, cy
            if "K" in frame:
                frame_cx = frame["K"][0][2]
                frame_cy = frame["K"][1][2]
            if frame_cx == -1:
                frame_cx = image.size[0] / 2
                frame_cy = image.size[1] / 2
            
            # Calculate FOV based on format
            if use_fov:
                fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
                FovY = fovy 
                FovX = fovx
            else:
                # Use per-frame focal length if available, otherwise use global
                frame_fl_x = frame.get("fl_x", fl_x)
                frame_fl_y = frame.get("fl_y", fl_y)
                frame_w = frame.get("w", w if w else image.size[0])
                frame_h = frame.get("h", h if h else image.size[1])
                
                FovX = focal2fov(frame_fl_x, frame_w)
                FovY = focal2fov(frame_fl_y, frame_h)
            
            # Load SAM mask and CLIP features (following OpenGaussian convention)
            sam_mask = None
            mask_feat = None
            mask_seg_path = os.path.join(path, "language_features", f"{image_name}_s.npy")
            
            if os.path.exists(mask_seg_path):
                sam_mask = np.load(mask_seg_path)  # [level=4, H, W]
                sam_mask = torch.from_numpy(sam_mask)

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, 
                              cx=frame_cx, cy=frame_cy, image=image,  
                              image_path=image_path, 
                              image_name=image_name, width=image.size[0], height=image.size[1],
                              gt_mask={}, sentence=[], category=[], 
                              sam_mask=sam_mask, mask_feat=mask_feat))
    
    # sys.stdout.write('\n')
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, extension=".png"):
    # Auto-detect image extension
    for img_dir_name in ["color", "images"]:
        img_dir = os.path.join(path, img_dir_name)
        if os.path.exists(img_dir):
            jpg_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
            if jpg_files:
                extension = ".jpg"
                break
    
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    
    # print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)

    # Load ReferSplat annotations if available
    train_json_dir = os.path.join(path, "json", "train_json")
    test_json_dir = os.path.join(path, "json", "test_json")
    
    if os.path.exists(train_json_dir):
        train_cam_infos = load_refersplat_annotations(train_cam_infos, train_json_dir, path, 'pseudo_gt_mask')
        print(f"Loaded annotations for {len(train_cam_infos)} training cameras")
    
    if os.path.exists(test_json_dir):
        test_cam_infos = load_refersplat_annotations(test_cam_infos, test_json_dir, path, 'gt_mask')
        print(f"Loaded annotations for {len(test_cam_infos)} test cameras")

    nerf_normalization = getNerfppNorm(train_cam_infos)

    # Find point cloud file
    ply_path = os.path.join(path, "points3d.ply")
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    if pcd is None:
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        # storePly(ply_path, xyz, SH2RGB(shs) * 255)

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo
}
