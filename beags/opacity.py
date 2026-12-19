"""Opacity decay for the base training, instead of the periodic opacity reset of Gaussian splatting."""
import torch


@torch.no_grad()
def decay_opacity(opacity, factor):
    """Multiply the opacity of every Gaussian that the last view used by `factor`.

    `opacity` is the parameter before the sigmoid, with the gradient of the last backward pass. A Gaussian that took part in
    no pixel has gradient 0 and keeps its value. A Gaussian that the images need gets its opacity back from the gradient. One
    that they do not need falls below the pruning threshold.
    """
    if opacity.grad is None:  # the parameter was replaced by densification in this step
        return
    used = opacity.grad != 0
    value = (torch.sigmoid(opacity[used]) * factor).clamp_min(1e-6)
    opacity[used] = torch.logit(value)
