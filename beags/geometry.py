"""Pinhole geometry that agrees with the rasterizer: pixel (x, y) has integer coordinates and the principal
point is ((W - 1) / 2, (H - 1) / 2). `utils.point_utils.depths_to_points` uses W / 2 and is half a pixel off."""
import math
from dataclasses import dataclass

import torch


@dataclass
class Pinhole:
    width: int
    height: int
    fx: float
    fy: float
    w2c: torch.Tensor  # (4, 4), column-vector convention

    @classmethod
    def from_camera(cls, cam):
        w, h = int(cam.image_width), int(cam.image_height)
        return cls(w, h, w / (2 * math.tan(cam.FoVx / 2)), h / (2 * math.tan(cam.FoVy / 2)),
                   cam.world_view_transform.T.contiguous())

    @property
    def center(self):
        return (self.width - 1) / 2, (self.height - 1) / 2


def pixel_grid(width, height, device):
    """Pixel coordinates (H * W, 2) as (x, y), row by row."""
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    return torch.stack([x, y], -1).reshape(-1, 2).float()


def lift(cam, xy, depth):
    """World points of the pixels `xy` (N, 2) at z-depth `depth` (N)."""
    cx, cy = cam.center
    local = torch.stack([(xy[:, 0] - cx) / cam.fx * depth, (xy[:, 1] - cy) / cam.fy * depth, depth], -1)
    return (local - cam.w2c[:3, 3]) @ cam.w2c[:3, :3]


def project(cam, points):
    """Pixel coordinates (N, 2) and z-depth (N) of world points. Coordinates are meaningless where z <= 0."""
    local = points @ cam.w2c[:3, :3].T + cam.w2c[:3, 3]
    cx, cy = cam.center
    z = local[:, 2]
    safe = torch.where(z > 0, z, torch.ones_like(z))
    return torch.stack([local[:, 0] / safe * cam.fx + cx, local[:, 1] / safe * cam.fy + cy], -1), z


def in_frame(cam, xy):
    return ((xy[:, 0] >= -0.5) & (xy[:, 0] < cam.width - 0.5) &
            (xy[:, 1] >= -0.5) & (xy[:, 1] < cam.height - 0.5))
