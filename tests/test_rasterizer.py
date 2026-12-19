"""GPU tests of the labelled rasterizer.

The parity test needs reference tensors of the unmodified rasterizer: run `python -m tests.synthetic ref.pt` in an
environment with hbb1/diff-surfel-rasterization at 7bdbd51 and set BEAGS_REFERENCE=ref.pt.
"""
import os
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from beags.labels import view_votes
from gaussian_renderer import render
from tests.synthetic import TestCamera, random_splats, rasterize, reference_outputs, to_leaves

L = 4
GEOMETRY = ("xyz", "scale", "rot", "opacity")


def labels_for(camera, n, seed=3, unlabelled=True):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(-1 if unlabelled else 0, L, (camera.image_height // 8 + 1, camera.image_width // 8 + 1), generator=g)
    pixels = blocks.repeat_interleave(8, 0).repeat_interleave(8, 1)[:camera.image_height, :camera.image_width]
    return pixels.int().cuda().contiguous(), torch.randint(0, L, (n,), generator=g).int().cuda()


def close(a, b, rtol):
    assert (a - b).abs().max() <= rtol * max(float(b.abs().max()), 1e-12), float((a - b).abs().max() / b.abs().max())


@pytest.mark.parametrize("labels", [False, True])
def test_parity_with_the_unmodified_rasterizer(labels):
    path = os.environ.get("BEAGS_REFERENCE")
    if not path:
        pytest.skip("BEAGS_REFERENCE is not set")
    extra = {}
    if labels:
        extra["pixel_labels"], extra["gaussian_labels"] = labels_for(TestCamera(), 400)
    new, ref = reference_outputs(**extra), torch.load(path)
    assert torch.equal(new["radii"].cpu(), ref["radii"])
    for k in ref:
        if k != "radii":
            close(new[k].detach().cpu(), ref[k], 1e-4 if k.startswith("grad") else 1e-5)


def test_boundary_channel_values():
    cam, p = TestCamera(), to_leaves(random_splats())
    pixels, splats = labels_for(cam, 400)
    alpha = rasterize(cam, p)[2][1]
    assert alpha.max() > 0.5
    boundary = rasterize(cam, p, pixel_labels=pixels, gaussian_labels=splats)[2]
    assert boundary.shape[0] == 8 and rasterize(cam, p)[2].shape[0] == 7
    boundary = boundary[7]
    assert (boundary[pixels == -1] == 0).all()
    matched = torch.zeros_like(alpha)
    for k in range(L):
        own = rasterize(cam, {**p, "color": (splats == k).float()[:, None].expand(-1, 3)})[0][0]
        matched[pixels == k] = own[pixels == k]
    valid = pixels >= 0
    close((boundary + matched)[valid], alpha[valid], 1e-5)
    same = torch.full_like(pixels, 2)
    assert (rasterize(cam, p, pixel_labels=same, gaussian_labels=torch.full_like(splats, 2))[2][7] == 0).all()
    close(rasterize(cam, p, pixel_labels=same, gaussian_labels=torch.full_like(splats, 1))[2][7], alpha, 1e-5)


def model(p):
    return SimpleNamespace(get_xyz=p["xyz"], get_opacity=p["opacity"], get_scaling=p["scale"], get_rotation=p["rot"],
                           active_sh_degree=0, get_features=None)


PIPE = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=0.0, abs_grad=False, near_plane=0.2)


@pytest.mark.parametrize("num_labels", [3, 4, 7])
def test_votes_sum_to_the_accumulated_alpha(num_labels):
    cam, p = TestCamera(), to_leaves(random_splats())
    pixels, _ = labels_for(cam, 400)
    pixels = pixels.clamp(max=num_labels - 1)
    votes = view_votes(cam, model(p), PIPE, pixels, num_labels)
    alpha = rasterize(cam, p)[2][1]
    assert votes.shape == (400, num_labels) and (votes >= 0).all()
    for k in range(num_labels):
        assert votes[:, k].sum().item() == pytest.approx(alpha[pixels == k].sum().item(), rel=1e-3, abs=1e-3)
    # a single splat: its votes are its own weights
    i = int(votes.sum(1).argmax())
    own = rasterize(cam, {**p, "color": (torch.arange(400).cuda() == i).float()[:, None].expand(-1, 3)})[0][0]
    for k in range(num_labels):
        assert votes[i, k].item() == pytest.approx(own[pixels == k].sum().item(), rel=1e-3, abs=1e-3)
    with pytest.raises(ValueError):
        view_votes(cam, model(p), PIPE, pixels + num_labels, num_labels)


def test_subset_render():
    cam, p = TestCamera(), to_leaves(random_splats())
    everything, nothing = torch.ones(400, dtype=torch.bool).cuda(), torch.zeros(400, dtype=torch.bool).cuda()
    bg = torch.zeros(3).cuda()
    full = render(cam, model(p), PIPE, bg, override_color=p["color"])["render"]
    assert torch.equal(full, render(cam, model(p), PIPE, bg, override_color=p["color"], gaussian_mask=everything)["render"])
    assert (render(cam, model(p), PIPE, bg, override_color=p["color"], gaussian_mask=nothing)["render"] == 0).all()


def test_boundary_gradient_equals_the_multi_pass_oracle():
    """For every label k, render "not k" over the pixels of k, with the splats of label k held constant."""
    cam, p = TestCamera(), to_leaves(random_splats())
    pixels, splats = labels_for(cam, 400)
    weight = torch.rand(pixels.shape, generator=torch.Generator().manual_seed(1)).cuda()
    loss = (rasterize(cam, p, pixel_labels=pixels, gaussian_labels=splats)[2][7] * weight).sum()
    grads = torch.autograd.grad(loss, [p[k] for k in (*GEOMETRY, "color")])
    oracle = 0
    for k in range(L):
        own = (splats == k)[:, None]
        q = {name: torch.where(own, p[name].detach(), p[name]) for name in GEOMETRY}
        q["color"] = (~own).float().expand(-1, 3)
        oracle = oracle + (rasterize(cam, q)[0][0] * weight * (pixels == k)).sum()
    assert loss.item() == pytest.approx(oracle.item(), rel=1e-4)
    for got, want in zip(grads, torch.autograd.grad(oracle, [p[k] for k in GEOMETRY])):
        assert want.abs().max() > 0
        close(got, want, 1e-3)
    assert (grads[-1] == 0).all()  # no gradient on colours


def test_boundary_gradient_equals_finite_differences():
    # Three large splats cover the image, so no cutoff is active; the first one straddles the label edge. They face
    # the camera: for large tilted splats the gradients of the unmodified rasterizer already differ from finite
    # differences. Arbitrary orientations are covered by the multi-pass test above.
    cam = TestCamera(33, 33)
    half = torch.zeros(33, 33, dtype=torch.int32).cuda()
    half[:, 16:] = 1
    splats = torch.tensor([0, 1, 0], dtype=torch.int32).cuda()
    base = {"xyz": torch.tensor([[0.1, 0.0, 3.0], [-0.1, 0.1, 4.0], [0.0, -0.1, 5.0]]), "scale": torch.tensor([[2.0, 2.2], [2.5, 2.4], [3.0, 3.1]]),
            "rot": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1), "opacity": torch.tensor([[0.4], [0.5], [0.3]]), "color": torch.ones(3, 3)}
    p = to_leaves(base)
    boundary = lambda q: rasterize(cam, q, pixel_labels=half, gaussian_labels=splats)[2][7]
    grads = dict(zip(GEOMETRY, torch.autograd.grad(boundary(p).sum(), [p[k] for k in GEOMETRY])))
    for i in range(3):
        wrong_here = half != splats[i]
        for name, eps in (("opacity", 1e-2), ("xyz", 1e-2), ("scale", 2e-2), ("rot", 5e-3)):
            for c in range(base[name].shape[1]):
                values = []
                for sign in (1, -1):
                    q = {k: v.clone() for k, v in base.items()}
                    q[name][i, c] += sign * eps
                    values.append(boundary({k: v.cuda() for k, v in q.items()})[wrong_here].double().sum().item())
                numeric = (values[0] - values[1]) / (2 * eps)
                assert grads[name][i, c].item() == pytest.approx(numeric, rel=0.02, abs=0.1), (i, name, c)


def test_correct_occluder_gets_no_gradient():
    cam = TestCamera(33, 33)
    base = random_splats(2)
    base["xyz"] = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 4.0]])
    base["scale"][:] = 1.0
    base["opacity"][:] = 0.5
    p = to_leaves(base)
    ones = torch.ones(33, 33, dtype=torch.int32).cuda()
    out = rasterize(cam, p, pixel_labels=ones, gaussian_labels=torch.tensor([1, 0], dtype=torch.int32).cuda())[2][7]
    for g in torch.autograd.grad(out.sum(), [p[k] for k in GEOMETRY]):
        assert (g[0] == 0).all()
    out = rasterize(cam, p, pixel_labels=ones, gaussian_labels=torch.tensor([1, 0], dtype=torch.int32).cuda())[2][7]
    assert torch.autograd.grad(out.sum(), p["opacity"])[0][1] > 0


def test_absolute_gradient_only_changes_the_densification_statistic():
    signed, absolute = reference_outputs(), reference_outputs(abs_grad=True)
    a, s = absolute["grad_screen"][:, :2], signed["grad_screen"][:, :2].abs()
    assert (a >= s * (1 - 1e-3) - 1e-5).all()
    assert (a > s * 1.1).float().mean() > 0.3
    for k in signed:
        if k not in ("grad_screen", "radii"):
            close(absolute[k], signed[k], 1e-4)


def test_invalid_labels_raise():
    cam, p = TestCamera(), to_leaves(random_splats())
    pixels, splats = labels_for(cam, 400)
    for a, b in ((pixels.long(), splats), (pixels, splats[:-1]), (pixels[:-1], splats), (pixels.cpu(), splats)):
        with pytest.raises(RuntimeError):
            rasterize(cam, p, pixel_labels=a, gaussian_labels=b)
    with pytest.raises(ValueError):
        rasterize(cam, p, pixel_labels=pixels)


def near_scene():
    """The random splats, plus one large splat 0.05 in front of the camera."""
    splats = random_splats()
    extra = {"xyz": [[0.0, 0.0, 0.05]], "scale": [[0.02, 0.02]], "rot": [[1.0, 0, 0, 0]], "opacity": [[0.6]], "color": [[1.0, 0, 0]]}
    return {k: torch.cat([v, torch.tensor(extra[k])]) for k, v in splats.items()}


def test_near_plane_has_no_effect_without_close_splats():
    default, explicit = reference_outputs(), reference_outputs(near_plane=0.01)
    for k in default:
        if k.startswith("grad_"):  # summed with float atomics, so the order of additions varies
            close(explicit[k], default[k], 1e-5)
        else:
            assert torch.equal(default[k], explicit[k]), k


def test_near_plane_decides_whether_a_close_splat_is_drawn():
    cam = TestCamera()
    for near, drawn in ((0.2, False), (0.01, True)):
        p = to_leaves(near_scene())
        color, radii, _ = rasterize(cam, p, near_plane=near)
        assert (radii[-1] > 0) == drawn
        grad = torch.autograd.grad(color.sum(), p["opacity"])[0][-1]
        assert (grad != 0) == drawn


def test_near_plane_gradient_equals_finite_differences():
    cam, splats = TestCamera(), near_scene()
    weights = torch.rand(3, cam.image_height, cam.image_width, generator=torch.Generator().manual_seed(5)).cuda()
    def loss(opacity):
        p = to_leaves({**splats, "opacity": opacity})
        return (rasterize(cam, p, near_plane=0.01)[0] * weights).sum(), p
    value, p = loss(splats["opacity"])
    analytic = torch.autograd.grad(value, p["opacity"])[0][-1, 0]
    step, shifted = 1e-2, splats["opacity"].clone()
    shifted[-1] += step
    plus = loss(shifted)[0]
    shifted[-1] -= 2 * step
    numeric = (plus - loss(shifted)[0]) / (2 * step)
    assert abs(float(analytic) - float(numeric)) <= 1e-2 * abs(float(numeric))


def test_invalid_near_plane_raises():
    cam, p = TestCamera(), to_leaves(random_splats())
    for near in (0.0, -1.0):
        with pytest.raises(RuntimeError, match="near_plane"):
            rasterize(cam, p, near_plane=near)


def test_distortion_stays_bounded_in_front_of_the_old_near_plane():
    # unclamped, the close splat would map to depth -3 and the distortion would reach about 4
    _, _, maps = rasterize(TestCamera(), to_leaves(near_scene()), near_plane=0.01)
    assert maps[1].max() > 0.5 and maps[6].max() <= 1.0
