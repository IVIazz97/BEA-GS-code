"""Refine a labelled 2DGS scene with the boundary and the occupancy loss.

    python finetune.py --base_path out/base --prep_path out/prep_consensus --output out/ft_full
"""
import json
import random
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from arguments import OptimizationParams
from beags.masks import NO_LABEL, boundary_weight
from beags.occupancy import VoxelGrid, occupancy_loss
from beags.provenance import check_config, read_config, write_config
from beags.stages import PixelLabels, default_pipeline, load_base
from gaussian_renderer import render
from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, ssim


def main(args):
    out, prep = Path(args.output), Path(args.prep_path)
    inputs = {"base": read_config(args.base_path), "prep": read_config(prep)}
    if inputs["prep"]["inputs"]["base"] != inputs["base"]:
        raise ValueError("the labels were prepared for a different base model")
    if (out / "config.json").exists():
        check_config(read_config(out), vars(args), inputs, out)
        print(f"{out} is already complete")
        return
    out.mkdir(parents=True, exist_ok=True)

    scene, gaussians = load_base(args.base_path, args.base_iteration)
    cameras, pipe, background = scene.getTrainCameras(), default_pipeline(args.base_path), torch.zeros(3, device="cuda")
    labels = torch.from_numpy(np.load(prep / "gaussian_labels.npy")).int().cuda()
    if len(labels) != len(gaussians.get_xyz):
        raise ValueError("the number of labels differs from the number of Gaussians")
    load_labels, summary = PixelLabels(prep), json.loads((prep / "summary.json").read_text())
    pixel_labels = {c.image_name: load_labels(c.image_name).to(torch.int8) for c in cameras}
    # the rasterizer only compares labels, so a value out of range would give a wrong loss instead of an error
    if labels.min() < 0 or labels.max() >= summary["num_labels"]:
        raise ValueError(f"Gaussian labels must be in [0, {summary['num_labels']})")
    if any(l.min() < NO_LABEL or l.max() >= summary["num_labels"] for l in pixel_labels.values()):
        raise ValueError(f"pixel labels must be in [{NO_LABEL}, {summary['num_labels']})")

    with np.load(prep / "cloud.npz") as cloud:
        grid = VoxelGrid(torch.from_numpy(cloud["xyz"]).cuda(), torch.from_numpy(cloud["label"]).cuda(), summary["voxel_side"])
    torch.cuda.empty_cache()

    # the learning rates are those of the last iterations of the base schedule, with a fresh optimizer
    opt = OptimizationParams(ArgumentParser())
    gaussians.training_setup(opt)
    offset = opt.position_lr_max_steps - args.iterations

    log, stack, start = [], [], time.time()
    for iteration in tqdm(range(1, args.iterations + 1), desc="Finetune", mininterval=5):
        gaussians.update_learning_rate(offset + iteration)
        if not stack:
            stack = list(cameras)
        cam = stack.pop(random.randrange(len(stack)))
        target = pixel_labels[cam.image_name].cuda().int()
        pkg = render(cam, gaussians, pipe, background, pixel_labels=target, gaussian_labels=labels)
        image, gt = pkg["render"], cam.original_image.cuda()

        terms = {
            "rgb": (1 - opt.lambda_dssim) * l1_loss(image, gt) + opt.lambda_dssim * (1 - ssim(image, gt)),
            "dist": args.lambda_dist * pkg["rend_dist"].mean(),
            "normal": args.lambda_normal * (1 - (pkg["rend_normal"] * pkg["surf_normal"]).sum(0)).mean(),
        }
        if args.lambda_bound > 0:
            terms["bound"] = args.lambda_bound * (pkg["boundary"] * boundary_weight(target, args.dilation_weight)).mean()
        outside = 0.0
        if args.lambda_occ > 0:
            occupancy, outside = occupancy_loss(gaussians.get_xyz, gaussians.get_rotation, gaussians.get_scaling,
                                                gaussians.get_opacity, labels, grid, args.samples)
            terms["occ"] = args.lambda_occ * occupancy
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss is not finite at iteration {iteration}: {terms}")
        loss.backward()

        with torch.no_grad():
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
            if iteration == 1 or iteration % args.prune_interval == 0:
                front = labels != 0
                log.append({
                    "iteration": iteration, **{k: float(v) for k, v in terms.items()}, "outside": outside,
                    "gaussians": len(labels), "foreground": int(front.sum()),
                    "foreground_opacity": float(gaussians.get_opacity[front].mean()),
                    "foreground_scale": float(gaussians.get_scaling[front].mean()),
                })
            if iteration % args.prune_interval == 0:
                remove = (gaussians.get_opacity < args.min_opacity).squeeze(1)
                gaussians.prune_points(remove)
                labels = labels[~remove]

    gaussians.save_ply(str(out / "point_cloud" / f"iteration_{args.iterations}" / "point_cloud.ply"))
    np.save(out / "gaussian_labels.npy", labels.cpu().numpy())
    (out / "log.json").write_text(json.dumps({
        "seconds": time.time() - start, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "steps": log}, indent=1))
    write_config(out, args, inputs)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base_path", required=True, help="output folder of train.py")
    parser.add_argument("--base_iteration", type=int, default=30_000)
    parser.add_argument("--prep_path", required=True, help="output folder of prepare.py")
    parser.add_argument("--output", required=True)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--lambda_bound", type=float, default=0.5)
    parser.add_argument("--lambda_occ", type=float, default=10.0)
    parser.add_argument("--samples", type=int, default=20, help="points per Gaussian in the occupancy loss (Z)")
    parser.add_argument("--dilation_weight", type=float, default=1.0, help="weight of the boundary loss next to label edges")
    parser.add_argument("--lambda_dist", type=float, default=100.0)
    parser.add_argument("--lambda_normal", type=float, default=0.05)
    parser.add_argument("--prune_interval", type=int, default=100)
    parser.add_argument("--min_opacity", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    safe_state(False, args.seed)
    main(args)
