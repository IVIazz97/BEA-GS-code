"""Run one scene of the benchmark: base model, preparation, finetune and evaluation. Finished stages are skipped.

    python scripts/reproduce.py --dataset mipnerf360 --scene garden \
        --data_root data --mask_root masks --output_root output --variants baseline full

Folders: <data_root>/<dataset>/<scene> is a COLMAP scene, <mask_root>/<dataset>/{sam2,gt_masks,gt_masks_extracted}/<scene>
holds the .npy masks. Results go to <output_root>/<dataset>/<scene>/.
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name: (use reprojection, extra arguments of finetune.py or None for no finetune)
VARIANTS = {
    "baseline": (False, None),                              # Table 3, row 1: labels from the input masks only
    "full": (True, []),                                     # R + B + O
    "no_occ": (True, ["--lambda_occ", "0"]),                # R + B
    "no_bound": (True, ["--lambda_bound", "0"]),            # R + O
    "no_reprojection": (False, []),                         # B + O
    "labels_only": (True, None),                            # R without finetune: the "before" model of the full method
    "dilation_0.1": (True, ["--dilation_weight", "0.1"]),
}


def run(script, *args):
    command = [sys.executable, str(ROOT / script), *map(str, args)]
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def main(args):
    config = json.loads((ROOT / "configs" / "datasets.json").read_text())[args.dataset]
    if args.scene not in config["scenes"]:
        raise ValueError(f"{args.scene} is not a scene of {args.dataset}: {config['scenes']}")
    id_maps = json.loads((ROOT / "configs" / "id_maps.json").read_text())
    masks = {k: Path(args.mask_root).resolve() / args.dataset / k / args.scene for k in ("sam2", "gt_masks", "gt_masks_extracted")}
    out = Path(args.output_root).resolve() / args.dataset / args.scene
    base = out / "base"

    if not (base / "config.json").exists():
        extra = ["--test_list", masks["gt_masks"]] if config["test_views"] == "gt_masks" else []
        extra += [] if args.signed_densification else ["--abs_grad"]
        run("train.py", "-s", Path(args.data_root).resolve() / args.dataset / args.scene, "-i", config["images"], "-m", base, "--eval",
            "--lambda_dist", 100, "--lambda_normal", 0.05, "--depth_ratio", 0, "--test_iterations", 30_000,
            "--save_iterations", 30_000, "--port", args.port, "--seed", args.seed, *extra)

    for name in args.variants:
        reprojection, finetune = VARIANTS[name]
        prep = out / ("prep_consensus" if reprojection else "prep_raw")
        run("prepare.py", "--base_path", base, "--masks", masks["sam2"], "--prep_path", prep, "--seed", args.seed,
            *([] if reprojection else ["--no_reprojection"]))
        model = prep
        if finetune is not None:
            model = out / f"ft_{name}"
            run("finetune.py", "--base_path", base, "--prep_path", prep, "--output", model, "--seed", args.seed, *finetune)
        metrics = out / f"metrics_{name}.json"
        if not metrics.exists():
            id_map = id_maps.get(f"{args.dataset}/{args.scene}")
            run("evaluate.py", "--base_path", base, "--model", model, "--gt_masks", masks["gt_masks"],
                "--gt_masks_extracted", masks["gt_masks_extracted"], "--output", metrics,
                *(["--id_map", json.dumps(id_map)] if id_map else []))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--mask_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--variants", nargs="*", default=["full"], choices=list(VARIANTS))
    parser.add_argument("--signed_densification", action="store_true", help="densify the base like upstream 2DGS, on signed gradients")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=6009, help="GUI port of train.py; parallel runs on one machine need different ports")
    main(parser.parse_args())
