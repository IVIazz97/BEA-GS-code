"""Segmentation metrics and PSNR of a labelled 2DGS scene.

    python evaluate.py --base_path out/base --model out/ft_full --gt_masks gt/garden \
        --gt_masks_extracted gt_extracted/garden --output out/ft_full/metrics.json

`--model` is a finetune folder. To score the base model, pass the folder of prepare.py: its labels are then used with
the Gaussians of the base.
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from beags.masks import MaskFolder
from beags.metrics import average, score_pair
from beags.provenance import check_config, make_config, read_config
from beags.stages import default_pipeline, load_base
from gaussian_renderer import render
from utils.general_utils import safe_state
from utils.image_utils import psnr

RENDERED_THRESHOLD, EXTRACTED_THRESHOLD = 0.5, 0.1


@torch.no_grad()
def score_view(cam, gaussians, pipe, labels, gt, gt_extracted, id_map):
    """Rows for every ground-truth object of one view, for both metric families."""
    black, rows = torch.zeros(3, device="cuda"), {"rendered": [], "extracted": []}
    for g in range(1, gt.shape[0]):
        own = labels == id_map[g]
        weight = render(cam, gaussians, pipe, black, override_color=own.float()[:, None].expand(-1, 3))["render"].mean(0)
        info = {"view": cam.image_name, "object": g, "label": id_map[g], "has_extracted_gt": gt_extracted is not None}
        rows["rendered"].append({**info, **score_pair((weight >= RENDERED_THRESHOLD).cpu().numpy(), gt[g].astype(bool))})
        if gt_extracted is not None:
            alpha = render(cam, gaussians, pipe, black, override_color=torch.ones_like(gaussians.get_xyz), gaussian_mask=own)["render"].mean(0)
            rows["extracted"].append({**info, **score_pair((alpha >= EXTRACTED_THRESHOLD).cpu().numpy(), gt_extracted[g].astype(bool))})
    return rows


@torch.no_grad()
def test_psnr(cameras, gaussians, pipe):
    per_channel, single = [], []
    for cam in cameras:
        image = render(cam, gaussians, pipe, torch.zeros(3, device="cuda"))["render"].clamp(0, 1)
        gt = cam.original_image.cuda().clamp(0, 1)
        per_channel.append(psnr(image, gt).mean().item())
        single.append(-10 * torch.log10(((image - gt) ** 2).mean()).item())
    return {"psnr": float(np.mean(per_channel)), "psnr_single_mse": float(np.mean(single)), "views": len(cameras)}


def main(args):
    model, output = Path(args.model), Path(args.output)
    inputs = {"base": read_config(args.base_path), "model": read_config(model)}
    if inputs["model"]["inputs"]["base"] != inputs["base"]:
        raise ValueError("the labels or the finetuned model belong to a different base model")
    if output.exists():
        check_config(json.loads(output.read_text())["config"], vars(args), inputs, output)
        print(f"{output} is already complete")
        return
    scene, gaussians = load_base(args.base_path, args.base_iteration, data_device="cpu")
    plys = sorted((model / "point_cloud").glob("iteration_*/point_cloud.ply"), key=lambda p: int(p.parent.name.split("_")[1]))
    if plys:
        gaussians.load_ply(str(plys[-1]))
    labels = torch.from_numpy(np.load(model / "gaussian_labels.npy")).int().cuda()
    if len(labels) != len(gaussians.get_xyz):
        raise ValueError("the number of labels differs from the number of Gaussians")

    pipe, gt, extracted = default_pipeline(), MaskFolder(args.gt_masks), MaskFolder(args.gt_masks_extracted)
    if gt.num_labels != extracted.num_labels or set(extracted.files) - set(gt.files):
        raise ValueError("the two ground-truth folders do not describe the same objects and views")
    id_map = {g: g for g in range(1, gt.num_labels)}
    if args.id_map:
        id_map = {int(g): int(k) for g, k in json.loads(args.id_map).items()}
        if set(id_map) != set(range(1, gt.num_labels)):
            raise ValueError("the id map must name every ground-truth object")

    views = [(cam, split) for split, cams in (("train", scene.getTrainCameras()), ("test", scene.getTestCameras()))
             for cam in cams if cam.image_name in gt]
    if {cam.image_name for cam, _ in views} != set(gt.files):
        raise ValueError("some ground-truth masks belong to no registered image")
    rows = {"rendered": [], "extracted": []}
    for cam, split in views:
        size = cam.image_width, cam.image_height
        ex = extracted.load(cam.image_name, *size) if cam.image_name in extracted else None
        for family, new in score_view(cam, gaussians, pipe, labels, gt.load(cam.image_name, *size), ex, id_map).items():
            rows[family] += [{**r, "split": split} for r in new]

    result = {
        "config": make_config(args, inputs), "id_map": id_map, "gaussians": len(labels), **test_psnr(scene.getTestCameras(), gaussians, pipe),
        "summary": {f: {rule: average(r, rule) for rule in ("paper", "strict")} for f, r in rows.items()}, "rows": rows,
    }
    output.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "config")}, indent=1))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base_path", required=True)
    parser.add_argument("--base_iteration", type=int, default=30_000)
    parser.add_argument("--model", required=True, help="output folder of finetune.py, or of prepare.py for the base model")
    parser.add_argument("--gt_masks", required=True, help="ground truth of the visible object pixels")
    parser.add_argument("--gt_masks_extracted", required=True, help="ground truth of the whole objects, without occluders")
    parser.add_argument("--id_map", default="", help='JSON that maps ground-truth ids to label ids, e.g. {"1": 2, "2": 1}')
    parser.add_argument("--output", required=True, help="JSON file for the results")
    args = parser.parse_args()
    safe_state(False)
    main(args)
