"""Object masks: loading, resizing, pixel labels and the boundary weight map.

A mask file is `<image_name>.npy` with shape (C, H, W). Channel 0 is background, channels 1..C-1 are objects.
Binary masks are bool or uint8; consensus masks are float scores in [0, 1].
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

NO_LABEL = -1


class MaskFolder:
    """Masks of one scene. The number of labels is read once, from all files, before any camera is created."""

    def __init__(self, path):
        self.path = Path(path)
        self.files = {f.name.split(".")[0]: f for f in sorted(self.path.glob("*.npy"))}
        if not self.files:
            raise FileNotFoundError(f"no .npy masks in {self.path}")
        shapes = {n: np.load(f, mmap_mode="r").shape for n, f in self.files.items()}
        if any(len(s) != 3 for s in shapes.values()):
            raise ValueError(f"masks in {self.path} must have shape (C, H, W)")
        channels = {s[0] for s in shapes.values()}
        if len(channels) != 1:
            raise ValueError(f"masks in {self.path} have different channel counts: {sorted(channels)}")
        self.num_labels = channels.pop()

    def __contains__(self, name):
        return name in self.files

    def load(self, name, width, height):
        """Mask of image `name` at the given size, as (C, height, width)."""
        return resize_mask(np.load(self.files[name]), width, height)


def resize_mask(mask, width, height):
    """Resize every channel. Binary masks stay uint8 {0, 1}: rounding to uint8 acts as the 0.5 threshold."""
    if mask.dtype == bool:
        mask = mask.astype(np.uint8)
    elif mask.dtype == np.uint8:
        if mask.max(initial=0) > 1:
            raise ValueError("uint8 masks must hold only 0 and 1")
    elif np.issubdtype(mask.dtype, np.floating):
        mask = mask.astype(np.float32)
        if not np.isfinite(mask).all():
            raise ValueError("mask scores must be finite")
    else:
        raise TypeError(f"unsupported mask dtype {mask.dtype}")
    if mask.shape[1:] == (height, width):
        return mask
    return np.stack([cv2.resize(c, (width, height), interpolation=cv2.INTER_LINEAR) for c in mask])


def pixel_labels(mask):
    """(C, H, W) mask to an int32 (H, W) label map: the best object channel if it exceeds 0.5, else background 0.

    If several objects tie, the lowest channel wins.
    """
    mask = torch.as_tensor(mask)
    labels = torch.zeros(mask.shape[1:], dtype=torch.int32, device=mask.device)
    best = torch.full(mask.shape[1:], 0.5, dtype=torch.float32, device=mask.device)
    for k in range(1, mask.shape[0]):
        score = mask[k].float()
        better = score > best
        labels[better] = k
        best = torch.where(better, score, best)
    return labels


def boundary_weight(labels, weight):
    """Weight map of the boundary loss: `weight` where the 3x3 neighbourhood holds another label, 1 elsewhere.

    Pixels without a label (-1) neither create a boundary nor lie on one.
    """
    valid = labels != NO_LABEL
    x = labels.float()[None, None]
    big = float(labels.max()) + 1
    v = valid[None, None]
    highest = F.max_pool2d(torch.where(v, x, torch.full_like(x, -big)), 3, stride=1, padding=1)
    lowest = -F.max_pool2d(torch.where(v, -x, torch.full_like(x, -big)), 3, stride=1, padding=1)
    on_edge = valid & (highest != lowest)[0, 0]
    return torch.where(on_edge, float(weight), 1.0)
