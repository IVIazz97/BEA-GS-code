"""Labels, consensus masks and the visibility point cloud of a trained 2DGS scene.

    python prepare.py --base_path out/base --masks masks/garden --prep_path out/prep_consensus
    python prepare.py --base_path out/base --masks masks/garden --prep_path out/prep_raw --no_reprojection
"""
import json
import time
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import torch

from beags.cloud import labelled_cloud
from beags.geometry import Pinhole
from beags.labels import assign_labels
from beags.masks import NO_LABEL, MaskFolder, pixel_labels
from beags.occupancy import voxel_side
from beags.provenance import check_config, read_config, write_config
from beags.reprojection import View, consensus_mask
from beags.stages import PixelLabels, default_pipeline, load_base
from gaussian_renderer import render
from utils.general_utils import safe_state

PALETTE = (np.array([[0.1, 0.1, 0.1]] + [np.array(cv2.cvtColor(np.uint8([[[(37 * k) % 180, 220, 255]]]), cv2.COLOR_HSV2RGB))[0, 0] / 255
                                        for k in range(63)]) * 255).astype(np.uint8)


def raw_labels(cam, masks):
    if cam.image_name not in masks:
        return torch.full((cam.image_height, cam.image_width), NO_LABEL, dtype=torch.int32)
    return pixel_labels(masks.load(cam.image_name, cam.image_width, cam.image_height))


@torch.no_grad()
def load_views(cameras, gaussians, pipe, masks):
    """Depth and mask of every training view, on the GPU. Binary masks take one byte per pixel and channel."""
    views = []
    for cam in cameras:
        depth = render(cam, gaussians, pipe, torch.zeros(3, device="cuda"))["surf_depth"][0]
        mask = None
        if cam.image_name in masks:
            mask = torch.from_numpy(masks.load(cam.image_name, cam.image_width, cam.image_height)).cuda()
        views.append(View(Pinhole.from_camera(cam), depth, mask))
    return views


def save_preview(path, cam, before, after):
    image = (cam.original_image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    panels = [image] + [(0.4 * image + 0.6 * PALETTE[np.maximum(l.cpu().numpy(), 0)]).astype(np.uint8) for l in (before, after)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(panels, 1)[..., ::-1])


def main(args):
    out, inputs = Path(args.prep_path), {"base": read_config(args.base_path)}
    if (out / "config.json").exists():
        check_config(read_config(out), vars(args), inputs, out)
        print(f"{out} is already complete")
        return
    out.mkdir(parents=True, exist_ok=True)
    scene, gaussians = load_base(args.base_path, args.base_iteration, data_device="cpu")
    cameras, pipe, masks, timing = scene.getTrainCameras(), default_pipeline(args.base_path), MaskFolder(args.masks), {}
    missing = [c.image_name for c in cameras if c.image_name not in masks]
    if len(missing) == len(cameras):
        raise ValueError("no training view has a mask: do the file names match the image names?")
    store, changed = PixelLabels(out), []

    start = time.time()
    views = None if args.no_reprojection else load_views(cameras, gaussians, pipe, masks)
    preview = set(np.linspace(0, len(cameras) - 1, args.previews).astype(int).tolist()) if args.previews else set()
    for i, cam in enumerate(cameras):
        before = raw_labels(cam, masks)
        labels = before if views is None else pixel_labels(consensus_mask(views[i], views, args.tolerance)).cpu()
        store.save(cam.image_name, labels)
        changed.append(float((labels != before).float().mean()))
        if i in preview:
            save_preview(out / "previews" / f"{cam.image_name}.png", cam, before, labels)
    del views
    torch.cuda.empty_cache()
    timing["pixel_labels"] = time.time() - start

    start = time.time()
    labels = assign_labels(cameras, gaussians, pipe, store, masks.num_labels)
    np.save(out / "gaussian_labels.npy", labels.cpu().numpy())
    timing["gaussian_labels"] = time.time() - start

    start = time.time()
    xyz, point_labels = labelled_cloud(cameras, gaussians, pipe, labels, masks.num_labels, args.cloud_width)
    np.savez(out / "cloud.npz", xyz=xyz, label=point_labels)
    timing["cloud"] = time.time() - start

    start = time.time()
    side = voxel_side(xyz, args.k)
    timing["voxel_side"] = time.time() - start
    summary = {
        "num_labels": masks.num_labels, "views": len(cameras), "views_without_mask": missing,
        "changed_pixels": float(np.mean(changed)), "gaussians": len(labels),
        "gaussians_per_label": torch.bincount(labels, minlength=masks.num_labels).tolist(),
        "points": len(xyz), "points_per_label": np.bincount(point_labels, minlength=masks.num_labels).tolist(),
        "voxel_side": side, "extent": float(scene.cameras_extent), "seconds": timing,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    write_config(out, args, inputs)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base_path", required=True, help="output folder of train.py")
    parser.add_argument("--base_iteration", type=int, default=30_000)
    parser.add_argument("--masks", required=True, help="folder with one <image name>.npy of shape (C, H, W) per image")
    parser.add_argument("--prep_path", required=True, help="output folder")
    parser.add_argument("--no_reprojection", action="store_true", help="use the input masks as they are")
    parser.add_argument("--tolerance", type=float, default=0.01, help="round-trip error, in image coordinates that span [-1, 1]")
    parser.add_argument("--cloud_width", type=int, default=1600, help="largest image width for the point cloud")
    parser.add_argument("--k", type=float, default=2000, help="expected number of points per voxel")
    parser.add_argument("--previews", type=int, default=4, help="number of image / input label / final label previews")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    safe_state(False, args.seed)
    main(args)
