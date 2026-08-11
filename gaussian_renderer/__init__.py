#
# Copyright (C) 2024, Gaga
# Gaga research group, https://github.com/weijielyu/Gaga
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None,
           override_xyz = None, override_rotation = None, render_depth = False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!

    Optional articulation/refinement hooks (all default to the original behaviour
    so every existing call site is unaffected):
        override_xyz      : (N, 3) tensor replacing ``pc.get_xyz`` as the splat
                            centres.  Used to render rigidly-transformed parts
                            while keeping gradients flowing to the transform.
        override_rotation : (N, 4) quaternion tensor replacing ``pc.get_rotation``
                            so a part's Gaussians can be re-oriented.
        render_depth      : when True a second, differentiable "depth-as-colour"
                            pass is run (per-Gaussian camera-space z splatted with
                            the same alpha compositing) and returned under
                            ``render_depth``.
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # Allow rigidly-transformed centres / orientations (articulation refinement).
    means3D = pc.get_xyz if override_xyz is None else override_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation if override_rotation is None else override_rotation

    # Object/identity features are always required by this fork's rasterizer.
    sh_objs = pc.get_objects

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (means3D - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, radii, rendered_seg = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        sh_objs = sh_objs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    results = {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "render_seg": rendered_seg}

    if render_depth:
        # Depth-as-colour pass: splat each Gaussian's camera-space z (the same
        # quantity the bbox/projection code uses) with the SAME alpha
        # compositing as RGB.  This is fully differentiable w.r.t. ``means3D``
        # (and hence the articulation parameters that produced override_xyz),
        # because the per-Gaussian depth is computed here in PyTorch.
        ones = torch.ones((means3D.shape[0], 1), dtype=means3D.dtype, device=means3D.device)
        means3D_hom = torch.cat([means3D, ones], dim=1)
        cam_space = means3D_hom @ viewpoint_camera.world_view_transform  # row-vector convention
        depth_per_gaussian = cam_space[:, 2:3].repeat(1, 3)              # (N, 3)
        depth_image, _, _ = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = None,
            sh_objs = sh_objs,
            colors_precomp = depth_per_gaussian,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
        results["render_depth"] = depth_image[0:1]  # (1, H, W) — channels are identical

    return results