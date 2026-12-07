"""Point cloud of the visible object surfaces, with one label per point."""
import copy

import numpy as np
import torch

from beags.geometry import Pinhole, lift, pixel_grid
from gaussian_renderer import render
from scene.cameras import MiniCam


def cloud_camera(cam, max_width=1600):
    """The same view at the size of the original image, limited to `max_width`. No image is needed for this.

    The voxel size follows from the density of the cloud, so the cloud has its own resolution, independent of the
    resolution of the training images.
    """
    scale = max(1.0, cam.colmap_width / max_width)
    return MiniCam(int(cam.colmap_width / scale), int(cam.colmap_height / scale), cam.FoVy, cam.FoVx,
                   cam.znear, cam.zfar, cam.world_view_transform, cam.full_proj_transform)


@torch.no_grad()
def labelled_cloud(cameras, gaussians, pipe, labels, num_labels, max_width=1600):
    """Back-project, per view and object, the pixels where the object holds at least half of the blending weight.

    Background gets no points. Returns float32 positions (N, 3) and uint8 labels (N).
    """
    pipe = copy.copy(pipe)
    pipe.depth_ratio = 1.0  # median depth
    xyz, label = [], []
    for full_cam in cameras:
        cam = cloud_camera(full_cam, max_width)
        pinhole = Pinhole.from_camera(cam)
        grid = pixel_grid(cam.image_width, cam.image_height, "cuda")
        for first in range(1, num_labels, 3):
            ids = torch.arange(first, first + 3, device="cuda")
            colors = (labels[:, None] == ids).float()
            out = render(cam, gaussians, pipe, torch.zeros(3, device="cuda"), override_color=colors)
            depth = out["surf_depth"].flatten()
            for k, weight in zip(ids.tolist(), out["render"].flatten(1)):
                keep = (weight >= 0.5) & (depth > 0)
                if k < num_labels and keep.any():
                    xyz.append(lift(pinhole, grid[keep], depth[keep]).cpu().numpy().astype(np.float32))
                    label.append(np.full(len(xyz[-1]), k, np.uint8))
    if not xyz:
        raise RuntimeError("no object is visible in any training view")
    return np.concatenate(xyz), np.concatenate(label)
