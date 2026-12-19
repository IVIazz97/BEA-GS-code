import torch

from beags.opacity import decay_opacity


def test_decay_acts_only_on_used_gaussians():
    opacity = torch.nn.Parameter(torch.logit(torch.tensor([[0.8], [0.5], [0.06], [1e-7]])))
    before = opacity.detach().clone()
    opacity.grad = torch.tensor([[0.1], [0.0], [-0.2], [0.3]])
    decay_opacity(opacity, 0.9)
    after = torch.sigmoid(opacity.detach())[:, 0]
    torch.testing.assert_close(after[[0, 2]], torch.tensor([0.72, 0.054]), atol=1e-5, rtol=0)
    assert opacity[1] == before[1]
    assert torch.isfinite(opacity).all()


def test_no_gradient_changes_nothing():
    opacity = torch.nn.Parameter(torch.zeros(3, 1))
    decay_opacity(opacity, 0.9)
    assert (opacity == 0).all()
