"""Check the masks of one scene, score the input masks against the ground truth and print the id map. CPU only.

    python scripts/check_masks.py --scene_path data/3dovs/bed --dataset 3dovs --scene bed --mask_root masks --match_ids

The input masks are scored like a prediction. This validates names, sizes, object ids and metrics before any training.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beags.id_map import match_ids
from beags.masks import MaskFolder, pixel_labels
from beags.metrics import average, score_pair
from beags.splits import is_test_view, read_test_names
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary


def main(args):
    config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "datasets.json").read_text())[args.dataset]
    sparse = Path(args.scene_path) / "sparse" / "0"
    images = read_extrinsics_binary(sparse / "images.bin").values()
    camera = next(iter(read_intrinsics_binary(sparse / "cameras.bin").values()))
    files = {Path(i.name).name.split(".")[0]: Path(i.name).name for i in images}
    names = sorted(files)
    folder = Path(args.scene_path) / config["images"]
    missing = [f for f in files.values() if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"registered images missing in {folder}: {missing}")

    root = Path(args.mask_root) / args.dataset
    sam, gt, extracted = (MaskFolder(root / kind / args.scene) for kind in ("sam2", "gt_masks", "gt_masks_extracted"))
    test_names = read_test_names(root / "gt_masks" / args.scene) if config["test_views"] == "gt_masks" else None
    test = {n for n, t in zip(names, is_test_view(names, test_names=test_names)) if t}

    from PIL import Image
    width, height = Image.open(folder / files[names[0]]).size
    if width > 1600:
        width, height = 1600, int(height / (width / 1600))
    shared = [n for n in gt.files if n in sam]
    load = lambda f, n: f.load(n, width, height)
    labels = {n: pixel_labels(load(sam, n)).numpy() for n in shared}
    id_map = {g: g for g in range(1, gt.num_labels)}
    if args.match_ids:
        id_map = match_ids([load(gt, n) for n in shared], [labels[n] for n in shared], sam.num_labels)
    rows = [{**score_pair(labels[n] == id_map[g], load(gt, n)[g].astype(bool)), "has_extracted_gt": n in extracted}
            for n in shared for g in id_map]
    result = {
        "registered": len(names), "train": len(names) - len(test), "test": len(test), "sam2": len(sam.files), "gt": len(gt.files),
        "gt_extracted": len(extracted.files), "gt_in_test": sum(n in test for n in gt.files),
        "gt_unregistered": [n for n in gt.files if n not in files], "train_without_sam2": sum(n not in sam for n in names if n not in test),
        "labels": sam.num_labels, "gt_labels": gt.num_labels, "camera_model": camera.model, "size": [width, height], "id_map": id_map,
        "input_mask_scores": average(rows) if any(r["has_extracted_gt"] for r in rows) else None,
    }
    print(json.dumps({f"{args.dataset}/{args.scene}": result}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene_path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--mask_root", required=True, help="contains <dataset>/{sam2,gt_masks,gt_masks_extracted}/<scene>/*.npy")
    parser.add_argument("--match_ids", action="store_true")
    main(parser.parse_args())
