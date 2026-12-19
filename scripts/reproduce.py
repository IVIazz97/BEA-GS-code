"""Run one scene of the benchmark: base model, preparation, finetune and evaluation.

Finished stages are skipped. If one was made with other settings, the script stops: use one output root per configuration.

    python scripts/reproduce.py --dataset mipnerf360 --scene garden \
        --data_root data --mask_root masks --output_root output --variants baseline full

Folders: <data_root>/<dataset>/<scene> is a COLMAP scene, <mask_root>/<dataset>/{sam2,gt_masks,gt_masks_extracted}/<scene>
holds the .npy masks. Results go to <output_root>/<dataset>/<scene>/. The variants of a scene share files, so run them in
one command; a second process on the same scene and output root is refused.
"""
import argparse
import fcntl
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beags.provenance import check_config, read_config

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


# base settings that bases made before they existed do not record; a missing one means the value given here
OPTIONAL = {"opacity_decay": 1.0, "near_plane": 0.2}


def main(args):
    config = json.loads((ROOT / "configs" / "datasets.json").read_text())[args.dataset]
    if args.scene not in config["scenes"]:
        raise ValueError(f"{args.scene} is not a scene of {args.dataset}: {config['scenes']}")
    id_maps = json.loads((ROOT / "configs" / "id_maps.json").read_text())
    masks = {k: Path(args.mask_root).resolve() / args.dataset / k / args.scene for k in ("sam2", "gt_masks", "gt_masks_extracted")}
    out = Path(args.output_root).resolve() / args.dataset / args.scene
    base = out / "base"
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".lock", "w")  # released when the process ends, also if it is killed
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another process is working on {out}")

    settings = {
        "source_path": Path(args.data_root).resolve() / args.dataset / args.scene, "images": config["images"],
        "test_list": masks["gt_masks"] if config["test_views"] == "gt_masks" else "", "iterations": 30_000,
        "lambda_dist": 100.0, "lambda_normal": 0.05, "depth_ratio": 0.0, "densify_until_iter": args.densify_until_iter, "seed": args.seed}
    if args.opacity_decay != 1.0:  # recorded only when used, so that bases made before this option stay reusable
        settings["opacity_decay"] = args.opacity_decay
    if args.near_plane != 0.2:  # the same for the near plane; the later stages read it from the base
        settings["near_plane"] = args.near_plane
    if args.no_regularisers:
        settings.update(lambda_dist=0.0, lambda_normal=0.0)
    switches = {"eval": True, "abs_grad": args.absolute_densification}
    if (base / "config.json").exists():
        stored = read_config(base)
        check_config({**OPTIONAL, **stored}, {**OPTIONAL, **settings, **switches}, None, base)
        print(f"{base} is already complete")
    else:
        run("train.py", "-m", base, "--test_iterations", 30_000, "--save_iterations", 30_000, "--port", args.port,
            *(a for k, v in settings.items() if v != "" for a in (f"--{k}", v)), *(f"--{k}" for k, on in switches.items() if on))

    for name in args.variants:
        reprojection, finetune = VARIANTS[name]
        prep = out / ("prep_consensus" if reprojection else "prep_raw")
        run("prepare.py", "--base_path", base, "--masks", masks["sam2"], "--prep_path", prep, "--seed", args.seed,
            *([] if reprojection else ["--no_reprojection"]))
        model = prep
        if finetune is not None:
            model = out / f"ft_{name}"
            run("finetune.py", "--base_path", base, "--prep_path", prep, "--output", model, "--seed", args.seed,
                "--lambda_dist", settings["lambda_dist"], "--lambda_normal", settings["lambda_normal"], *finetune)
        id_map = id_maps.get(f"{args.dataset}/{args.scene}")
        run("evaluate.py", "--base_path", base, "--model", model, "--gt_masks", masks["gt_masks"],
            "--gt_masks_extracted", masks["gt_masks_extracted"], "--output", out / f"metrics_{name}.json",
            *(["--id_map", json.dumps(id_map)] if id_map else []))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--mask_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--variants", nargs="*", default=["full"], choices=list(VARIANTS))
    parser.add_argument("--absolute_densification", action="store_true",
                        help="densify the base on absolute instead of signed gradients; training is unstable on some scenes")
    parser.add_argument("--no_regularisers", action="store_true", help="train and finetune without the depth distortion and normal losses")
    parser.add_argument("--densify_until_iter", type=int, default=15_000)
    parser.add_argument("--opacity_decay", type=float, default=1.0,
                        help="below 1: no opacity reset in the base; the opacity of every Gaussian a view uses is multiplied by this (0.999)")
    parser.add_argument("--near_plane", type=float, default=0.2, help="surfels closer to the camera than this are not drawn, in all stages")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=6009, help="GUI port of train.py; parallel runs on one machine need different ports")
    main(parser.parse_args())
