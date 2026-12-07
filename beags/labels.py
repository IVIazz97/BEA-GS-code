"""One object label per Gaussian, by majority vote over the training views."""
import torch

from gaussian_renderer import render


def view_votes(camera, gaussians, pipe, pixel_labels, num_labels):
    """Votes (P, L) of one view: the blending weight of every Gaussian, summed over the pixels of each label.

    The weight of a Gaussian at a pixel is the derivative of the pixel colour with respect to the Gaussian colour.
    A backward pass with the mask of label k as incoming gradient therefore returns the votes for label k, and the
    three colour channels handle three labels at once.
    """
    if pixel_labels.min() < -1 or pixel_labels.max() >= num_labels:
        raise ValueError(f"pixel labels outside [-1, {num_labels})")
    colors = torch.zeros_like(gaussians.get_xyz).requires_grad_(True)
    image = render(camera, gaussians, pipe, torch.zeros(3, device=colors.device), override_color=colors)["render"]
    votes = []
    for first in range(0, num_labels, 3):
        labels = torch.arange(first, first + 3, device=colors.device)
        one_hot = (pixel_labels[None] == labels[:, None, None]) & (labels < num_labels)[:, None, None]
        votes.append(torch.autograd.grad(image, colors, one_hot.float(), retain_graph=first + 3 < num_labels)[0])
    return torch.cat(votes, 1)[:, :num_labels]


def assign_labels(cameras, gaussians, pipe, load_pixel_labels, num_labels):
    """Label (P, int32) with the most votes over all `cameras`. A Gaussian without any vote is background (0)."""
    votes = torch.zeros(gaussians.get_xyz.shape[0], num_labels, device="cuda")
    for cam in cameras:
        votes += view_votes(cam, gaussians, pipe, load_pixel_labels(cam.image_name).cuda(), num_labels)
    return votes.argmax(1).int()
