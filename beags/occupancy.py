"""Visibility voxel grid and the 3D occupancy loss."""
import math

import numpy as np
import torch
from scipy.spatial import cKDTree

INDEX_BITS, LABEL_BITS = 19, 6


def voxel_side(points, target_points=2000, neighbours=25, trim=0.05, queries=500_000, seed=0):
    """Side of a cube that holds `target_points` points at the typical density of the cloud.

    The density comes from the radius r that holds `neighbours` points (the query point included):
    rho = neighbours / (4/3 pi r^3). r is the median over the cloud without its lowest and highest `trim` quantile.
    `target_points` is the parameter k of the paper. It is not the number of neighbours of the query: on a surface
    the two choices differ, because the number of points grows with r^2 and not with r^3.
    """
    points = np.asarray(points, np.float32)
    if len(points) < neighbours:
        raise ValueError(f"the cloud has only {len(points)} points")
    sample = points
    if len(points) > queries:
        sample = points[np.random.default_rng(seed).choice(len(points), queries, replace=False)]
    tree = cKDTree(points, balanced_tree=False, compact_nodes=False)
    radius = tree.query(sample, k=[neighbours], workers=-1)[0][:, 0]
    low, high = np.quantile(radius, [trim, 1 - trim])
    r = float(np.median(radius[(radius >= low) & (radius <= high)]))
    if r <= 0:
        raise ValueError("the cloud consists of duplicated points")
    density = neighbours / (4 / 3 * math.pi * r ** 3)
    return (target_points / density) ** (1 / 3)


class VoxelGrid:
    """Set of (voxel, label) pairs near the visible surface of each object.

    A voxel that holds points of several objects counts as empty. Every remaining voxel also covers its 26
    neighbours for its own label, so one lookup answers whether any voxel around a point belongs to the object.
    """

    def __init__(self, points, labels, side):
        if int(labels.max()) >= 2 ** LABEL_BITS or int(labels.min()) < 1:
            raise ValueError(f"object labels must lie in [1, {2 ** LABEL_BITS})")
        self.side = float(side)
        self.origin = points.min(0).values
        voxel = self._voxel(points)
        if int(voxel.max()) + 2 >= 2 ** INDEX_BITS:
            raise ValueError("the voxels are too small for the extent of the cloud")
        pairs = torch.unique(self._key(voxel, labels))
        _, inverse, count = torch.unique_consecutive(pairs >> LABEL_BITS, return_inverse=True, return_counts=True)
        pairs = pairs[count[inverse] == 1]
        if len(pairs) == 0:
            raise ValueError("every voxel holds points of several objects")
        near = torch.arange(-1, 2, device=points.device)
        offsets = torch.cartesian_prod(near, near, near)
        shifts = (offsets[:, 0] * 2 ** (2 * INDEX_BITS) + offsets[:, 1] * 2 ** INDEX_BITS + offsets[:, 2]) * 2 ** LABEL_BITS
        self.pairs = torch.unique((pairs[:, None] + shifts).flatten())

    def _voxel(self, points):
        # shifted by one, so that the neighbours of the first voxel keep a non-negative index
        return torch.floor((points - self.origin) / self.side).long() + 1

    @staticmethod
    def _key(voxel, labels):
        key = (voxel[:, 0] << 2 * INDEX_BITS) | (voxel[:, 1] << INDEX_BITS) | voxel[:, 2]
        return (key << LABEL_BITS) | labels.long()

    @torch.no_grad()
    def contains(self, points, labels):
        """True where `points` (N, 3) lie near the visible surface of the object `labels` (N)."""
        voxel = self._voxel(points)
        inside = ((voxel >= 0) & (voxel < 2 ** INDEX_BITS)).all(1)
        key = self._key(voxel.clamp(0, 2 ** INDEX_BITS - 1), labels)
        position = torch.searchsorted(self.pairs, key).clamp(max=len(self.pairs) - 1)
        return inside & (self.pairs[position] == key)


def tangents(quaternion):
    """The two in-plane axes of the splats, i.e. the first two columns of the rotation matrix of (w, x, y, z)."""
    w, x, y, z = torch.nn.functional.normalize(quaternion, dim=1).unbind(1)
    u = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1)
    v = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], 1)
    return u, v


def occupancy_loss(xyz, quaternion, scaling, opacity, labels, grid, samples=20, extent=3.0):
    """Penalise the parts of labelled Gaussians that stick out of the visible surface of their object.

    Points are drawn uniformly in [-extent, extent]^2 standard deviations on each splat. Points and the test against
    the grid are constants. The kernel is then evaluated at the fixed points with the live parameters, so the
    gradient reaches position, rotation and scale as well as opacity. Returns the mean over all samples and the
    share of samples outside.
    """
    chosen = labels != 0
    if not bool(chosen.any()):
        return xyz.sum() * 0, 0.0
    mu, scale, alpha, label = xyz[chosen], scaling[chosen], opacity[chosen].reshape(-1, 1), labels[chosen]
    t_u, t_v = tangents(quaternion[chosen])
    with torch.no_grad():
        uv = (torch.rand(len(mu), samples, 2, device=mu.device) * 2 - 1) * extent
        points = (mu[:, None] + uv[..., :1] * (scale[:, :1] * t_u)[:, None] + uv[..., 1:] * (scale[:, 1:2] * t_v)[:, None])
        outside = ~grid.contains(points.reshape(-1, 3), label.repeat_interleave(samples)).reshape(-1, samples)
    offset = points - mu[:, None]
    a = (offset * t_u[:, None]).sum(-1) / scale[:, :1]
    b = (offset * t_v[:, None]).sum(-1) / scale[:, 1:2]
    kernel = torch.exp(-0.5 * (a ** 2 + b ** 2))
    return (alpha * kernel * outside).mean(), float(outside.float().mean())
