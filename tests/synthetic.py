"""Small random splat scenes for the GPU tests. Only uses features of the unmodified rasterizer unless told otherwise."""
import math

import numpy as np
import torch

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from utils.graphics_utils import getProjectionMatrix, getWorld2View2

PARAMS = ("xyz", "scale", "rot", "opacity", "color")


class TestCamera:
    """Camera with every attribute that `render` needs. The size is no multiple of the 16-pixel tiles."""

    __test__ = False

    def __init__(self, width=83, height=57, fov=1.0):
        # the rasterizer recovers the image size from the focal length in its backward pass; pick a field of view
        # for which this does not round down to one pixel less
        for step in range(1000):
            fovx = fov + step * 1e-3
            fovy = 2 * math.atan(math.tan(fovx / 2) * height / width)
            if all(int(np.float32(np.float32(n / np.float32(2 * np.float32(math.tan(f / 2)))) * np.float32(math.tan(f / 2))) * 2) == n
                   for n, f in ((width, fovx), (height, fovy))):
                break
        else:
            raise RuntimeError("no suitable field of view")
        self.image_width, self.image_height, self.FoVx, self.FoVy = width, height, fovx, fovy
        self.znear, self.zfar = 0.01, 100.0
        self.world_view_transform = torch.tensor(getWorld2View2(np.eye(3), np.zeros(3))).T.cuda()
        proj = getProjectionMatrix(self.znear, self.zfar, fovx, fovy).T.cuda()
        self.full_proj_transform = self.world_view_transform @ proj
        self.camera_center = torch.zeros(3).cuda()


def random_splats(n=400, seed=0, size=0.25):
    g = torch.Generator().manual_seed(seed)
    z = torch.rand(n, 1, generator=g) * 4 + 2
    xy = (torch.rand(n, 2, generator=g) * 2 - 1) * z * torch.tensor([[0.55, 0.4]])
    return {
        "xyz": torch.cat([xy, z], 1),
        "scale": torch.rand(n, 2, generator=g) * size + 0.01,
        "rot": torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1),
        "opacity": torch.rand(n, 1, generator=g) * 0.8 + 0.05,
        "color": torch.rand(n, 3, generator=g),
    }


def to_leaves(splats):
    return {k: v.clone().cuda().requires_grad_(True) for k, v in splats.items()}


def rasterize(camera, p, means2D=None, **extra):
    settings = GaussianRasterizationSettings(
        image_height=camera.image_height, image_width=camera.image_width,
        tanfovx=math.tan(camera.FoVx / 2), tanfovy=math.tan(camera.FoVy / 2), bg=torch.zeros(3).cuda(),
        scale_modifier=1.0, viewmatrix=camera.world_view_transform, projmatrix=camera.full_proj_transform,
        sh_degree=0, campos=camera.camera_center, prefiltered=False, debug=False, **extra)
    if means2D is None:
        means2D = torch.zeros_like(p["xyz"])
    return GaussianRasterizer(settings)(means3D=p["xyz"], means2D=means2D, opacities=p["opacity"],
                                        colors_precomp=p["color"], scales=p["scale"], rotations=p["rot"])


def reference_outputs(**extra):
    """Images and gradients of a fixed scene under a fixed random loss on all seven standard auxiliary maps."""
    camera, p = TestCamera(), to_leaves(random_splats())
    screen = torch.zeros_like(p["xyz"]).requires_grad_(True)
    color, radii, maps = rasterize(camera, p, screen, **extra)
    g = torch.Generator().manual_seed(7)
    loss = (color * torch.randn(color.shape, generator=g).cuda()).sum()
    loss = loss + (maps[:7] * torch.randn(7, *maps.shape[1:], generator=g).cuda() * 0.1).sum()
    grads = torch.autograd.grad(loss, [*p.values(), screen])
    return {"color": color, "radii": radii, "maps": maps[:7], **{f"grad_{k}": v for k, v in zip([*p, "screen"], grads)}}


if __name__ == "__main__":
    # python -m tests.synthetic out.pt   (run this with the unmodified rasterizer)
    import sys
    torch.save({k: v.detach().cpu() for k, v in reference_outputs().items()}, sys.argv[1])
