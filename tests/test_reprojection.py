import math

import pytest
import torch

from beags.geometry import Pinhole, lift, pixel_grid, project
from beags.reprojection import View, consensus_mask

W, H = 64, 48


def camera(x=0.0, angle=0.0):
    c, s = math.cos(angle), math.sin(angle)
    w2c = torch.eye(4)
    w2c[:3, :3] = torch.tensor([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    w2c[:3, 3] = -w2c[:3, :3] @ torch.tensor([x, 0.0, 0.0])
    return Pinhole(W, H, 60.0, 60.0, w2c)


def plane_view(cam, z=4.0, occluder=None):
    """Depth and ids of the wall z = `z`. An optional square (x0, x1, y0, y1, z) stands in front of it."""
    xy = pixel_grid(W, H, "cpu")
    direction = lift(cam, xy, torch.ones(len(xy))) - lift(cam, xy, torch.zeros(len(xy)))
    origin = lift(cam, xy, torch.zeros(len(xy)))
    depth = (z - origin[:, 2]) / direction[:, 2]
    hit = torch.zeros(len(xy), dtype=torch.bool)
    if occluder is not None:
        x0, x1, y0, y1, zo = occluder
        d = (zo - origin[:, 2]) / direction[:, 2]
        p = origin + d[:, None] * direction
        hit = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
        depth = torch.where(hit, d, depth)
    return depth.reshape(H, W), hit.reshape(H, W), (origin + depth[:, None] * direction).reshape(H, W, 3)


def one_hot(labels, channels):
    return torch.stack([labels == k for k in range(channels)]).to(torch.uint8)


def test_lift_and_project_are_inverse():
    cam = camera(0.7, 0.2)
    xy = pixel_grid(W, H, "cpu")
    depth = torch.rand(len(xy)) * 5 + 1
    back, z = project(cam, lift(cam, xy, depth))
    assert torch.allclose(back, xy, atol=1e-3) and torch.allclose(z, depth, atol=1e-4)


def test_self_warp_is_exact():
    labels = torch.randint(0, 3, (H, W), generator=torch.Generator().manual_seed(1))
    depth = torch.rand(H, W, generator=torch.Generator().manual_seed(2)) * 5 + 1
    view = View(camera(0.3, 0.1), depth, one_hot(labels, 3))
    score = consensus_mask(view, [view])
    assert torch.equal(score[1:], view.mask[1:].float())  # includes row 0 and column 0


def test_majority_corrects_a_wrong_mask():
    views = []
    for i, x in enumerate((-0.2, -0.1, 0.0, 0.1, 0.2)):
        depth, _, points = plane_view(camera(x))
        labels = (points[..., 0].abs() < 1).long()
        if i == 2:
            labels = torch.where(points[..., 1] > 0, torch.zeros_like(labels), labels)  # lost half of the object
        views.append(View(camera(x), depth, one_hot(labels, 2)))
    _, _, points = plane_view(camera(0.0))
    inner = points[..., 0].abs() < 0.9
    score = consensus_mask(views[2], views)
    assert (score[1][inner] > 0.5).all()
    assert (score[1][points[..., 0].abs() > 1.1] == 0).all()


def test_hidden_surface_gets_no_vote_from_the_occluded_view():
    # the second camera sees an object (label 1) in front of the wall point that the first camera sees directly
    box = (0.4, 1.0, -0.5, 0.5, 2.0)
    depth_a, hit_a, points = plane_view(camera(0.0), occluder=box)
    depth_b, hit_b, _ = plane_view(camera(1.2), occluder=box)
    target = View(camera(0.0), depth_a, one_hot(hit_a.long(), 2))
    other = View(camera(1.2), depth_b, one_hot(hit_b.long(), 2))
    only_other = consensus_mask(target, [other])
    wall = ~hit_a
    uv, _ = project(other.camera, points.reshape(-1, 3))
    col, row = uv[:, 0].round().long(), uv[:, 1].round().long()
    ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    covered = torch.zeros(H * W, dtype=torch.bool)
    covered[ok] = hit_b[row[ok], col[ok]]
    hidden = wall & covered.reshape(H, W)
    assert hidden.sum() > 20                       # the test really contains hidden wall pixels
    assert (only_other[1][hidden] == 0).all()      # and the label of the box does not leak onto them


def test_absent_object_and_zero_hits():
    cam = camera()
    depth, _, _ = plane_view(cam)
    labels = torch.zeros(H, W, dtype=torch.long)
    labels[:, :20] = 1
    full = View(cam, depth, one_hot(labels, 3))
    lost = View(cam, depth, one_hot(torch.zeros_like(labels), 3))     # object 1 missing from the whole mask
    score = consensus_mask(full, [full, lost, lost, lost])
    assert (score[1][:, :20] == 1).all()                              # no vote against it
    assert (score[2] == 0).all() and torch.isfinite(score).all()      # object 2 is never present: 0, not NaN
    blind = View(cam, torch.zeros(H, W), None)
    assert (consensus_mask(blind, [full, blind])[1:] == 0).all()


def test_point_behind_the_reference_camera_is_rejected():
    cam = camera()
    depth, _, _ = plane_view(cam)
    behind = Pinhole(W, H, 60.0, 60.0, torch.diag(torch.tensor([-1.0, 1.0, -1.0, 1.0])))
    labels = torch.ones(H, W, dtype=torch.long)
    score = consensus_mask(View(cam, depth, None), [View(behind, depth, one_hot(labels, 2))])
    assert (score[1] == 0).all()
