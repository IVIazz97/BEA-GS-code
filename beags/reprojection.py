"""Multiview reprojection: replace every mask by the consensus of all training views."""
from dataclasses import dataclass
from typing import Optional

import torch

from beags.geometry import Pinhole, in_frame, lift, pixel_grid, project


@dataclass
class View:
    camera: Pinhole
    depth: torch.Tensor             # (H, W), 0 where nothing was rendered
    mask: Optional[torch.Tensor]    # (C, H, W), uint8, or None if the view has no mask

    def __post_init__(self):
        # one flag per channel: is the object visible anywhere in this mask?
        self.present = None if self.mask is None else self.mask.flatten(1).any(1)


def round_trip(target, reference, xy, points, tolerance):
    """Nearest reference pixel of every target pixel, and whether both views see the same surface there.

    The target pixel is lifted with the target depth and projected into the reference view. The pixel it lands on is
    lifted with the *reference* depth and projected back. If another surface hides the point, the way back ends
    somewhere else. `tolerance` is a distance in image coordinates that span [-1, 1] in both directions.
    """
    ref, tgt = reference.camera, target.camera
    p, z = project(ref, points)
    valid = (z > 0) & in_frame(ref, p)
    col = torch.floor(p[:, 0] + 0.5).clamp(0, ref.width - 1)
    row = torch.floor(p[:, 1] + 0.5).clamp(0, ref.height - 1)
    index = row.long() * ref.width + col.long()
    depth = reference.depth.flatten()[index]
    q, z_back = project(tgt, lift(ref, torch.stack([col, row], -1), depth))
    error = (q - xy) * 2 / torch.tensor([tgt.width, tgt.height], device=xy.device, dtype=xy.dtype)
    valid &= (depth > 0) & (z_back > 0) & in_frame(tgt, q) & (error.norm(dim=1) < tolerance)
    return index, valid


@torch.no_grad()
def consensus_mask(target, views, tolerance=0.01):
    """Consensus scores (C, H, W) in [0, 1] for `target`, voted by all `views` (including the target itself).

    The score of object k is the share of views that see the pixel and label it k, counted over the views in which k
    was segmented at all. A view that lost the object completely does not vote against it. Pixels that no such view
    sees get score 0. Channel 0 holds the remainder.
    """
    cam = target.camera
    device = target.depth.device
    xy, depth = pixel_grid(cam.width, cam.height, device), target.depth.flatten()
    points, has_depth = lift(cam, xy, depth), depth > 0
    channels = next(v.mask.shape[0] for v in views if v.mask is not None)
    hits = torch.zeros(channels, depth.numel(), device=device)
    seen = torch.zeros_like(hits)
    for view in views:
        if view.mask is None:
            continue
        index, valid = round_trip(target, view, xy, points, tolerance)
        valid &= has_depth
        hits += view.mask.flatten(1)[:, index] * valid
        seen += view.present[:, None] * valid
    score = torch.where(seen > 0, hits / seen.clamp(min=1), torch.zeros_like(hits))
    score[0] = 1 - score[1:].amax(0) if channels > 1 else 1
    return score.reshape(channels, cam.height, cam.width)
