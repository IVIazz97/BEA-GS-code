import math

import numpy as np
import pytest
import torch

from beags.occupancy import VoxelGrid, occupancy_loss, tangents, voxel_side


def brute_force(points, labels, side, query, query_labels):
    origin = points.min(0).values
    voxels = {}
    for v, l in zip(torch.floor((points - origin) / side).long().tolist(), labels.tolist()):
        voxels.setdefault(tuple(v), set()).add(l)
    pure = {v: next(iter(s)) for v, s in voxels.items() if len(s) == 1}
    out = []
    for v, l in zip(torch.floor((query - origin) / side).long().tolist(), query_labels.tolist()):
        out.append(any(pure.get((v[0] + a, v[1] + b, v[2] + c)) == l
                       for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)))
    return torch.tensor(out)


def test_lookup_equals_27_neighbour_search_with_touching_objects():
    g = torch.Generator().manual_seed(0)
    points = torch.rand(3000, 3, generator=g) * torch.tensor([4.0, 1.0, 1.0])
    labels = (points[:, 0] + 0.1 * torch.randn(3000, generator=g) > 2).long() + 1
    grid = VoxelGrid(points, labels.to(torch.uint8), 0.2)
    query = torch.rand(6000, 3, generator=g) * torch.tensor([6.0, 3.0, 3.0]) - 1
    query_labels = torch.randint(1, 3, (6000,), generator=g)
    expected = brute_force(points, labels, 0.2, query, query_labels)
    assert 0.05 < expected.float().mean() < 0.95
    assert torch.equal(grid.contains(query, query_labels), expected)
    assert not grid.contains(torch.full((1, 3), 1e9), torch.tensor([1])).any()


def test_mixed_voxel_counts_as_empty():
    points = torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [10.0, 0.0, 0.0]])
    grid = VoxelGrid(points, torch.tensor([1, 2, 1]), 1.0)
    assert not grid.contains(points[:1], torch.tensor([1])).any()
    assert grid.contains(points[2:], torch.tensor([1])).all()


def test_voxel_side_on_a_uniform_volume():
    points = np.random.default_rng(0).random((200_000, 3))
    side = voxel_side(points, target_points=200)
    assert 200_000 * side ** 3 == pytest.approx(200, rel=0.15)
    assert voxel_side(points, target_points=1600) == pytest.approx(2 * side, rel=1e-6)


def test_tangents_match_the_rotation_matrix():
    q = torch.randn(50, 4, generator=torch.Generator().manual_seed(3))
    u, v = tangents(q)
    assert torch.allclose((u * v).sum(1), torch.zeros(50), atol=1e-5) and torch.allclose(u.norm(dim=1), torch.ones(50))
    half = math.radians(90) / 2
    u, v = tangents(torch.tensor([[math.cos(half), 0, 0, math.sin(half)]]))  # 90 degrees about z
    assert torch.allclose(u, torch.tensor([[0.0, 1, 0]]), atol=1e-6) and torch.allclose(v, torch.tensor([[-1.0, 0, 0]]), atol=1e-6)


def splats(n=200):
    g = torch.Generator().manual_seed(5)
    xyz = torch.rand(n, 3, generator=g).requires_grad_()
    quat = torch.randn(n, 4, generator=g).requires_grad_()
    log_scale = (torch.randn(n, 2, generator=g) * 0.3 - 2).requires_grad_()
    logit = torch.randn(n, 1, generator=g).requires_grad_()
    return xyz, quat, log_scale, logit


def test_loss_moves_geometry_and_opacity_outside():
    far = VoxelGrid(torch.full((10, 3), 100.0), torch.ones(10, dtype=torch.long), 0.1)
    xyz, quat, log_scale, logit = splats()
    labels = torch.ones(200, dtype=torch.int32)
    labels[:50] = 0
    torch.manual_seed(0)
    loss, share = occupancy_loss(xyz, quat, log_scale.exp(), logit.sigmoid(), labels, far)
    loss.backward()
    assert share == 1.0
    for p in (xyz, log_scale, logit):
        assert (p.grad[50:].abs().sum(1) > 0).all()     # every labelled splat is pushed
        assert (p.grad[:50] == 0).all()                 # background is not
    assert (log_scale.grad[50:] >= 0).all()             # descent can only shrink
    assert (logit.grad[50:] > 0).all()
    # mean over foreground splats times samples: the kernel averages pi/18 * erf(3/sqrt(2))^2 over the square
    expected = logit.sigmoid()[50:].mean() * 2 * math.pi / 36 * math.erf(3 / math.sqrt(2)) ** 2
    assert loss.item() == pytest.approx(expected.item(), rel=0.1)


def test_loss_is_zero_inside_and_without_foreground():
    xyz, quat, log_scale, logit = splats()
    cover = torch.cartesian_prod(*[torch.arange(-2, 4, 0.25)] * 3)
    grid = VoxelGrid(cover, torch.ones(len(cover), dtype=torch.long), 0.5)
    loss, share = occupancy_loss(xyz, quat, log_scale.exp() * 0.3, logit.sigmoid(), torch.ones(200).int(), grid)
    loss.backward()
    assert loss == 0 and share == 0 and (log_scale.grad == 0).all()
    loss, _ = occupancy_loss(xyz, quat, log_scale.exp(), logit.sigmoid(), torch.zeros(200).int(), grid)
    loss.backward()
    assert loss == 0
