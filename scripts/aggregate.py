"""Collect metrics_<variant>.json of all scenes into one Markdown table next to the paper values.

    python scripts/aggregate.py --output_root output --variants baseline full --markdown results.md

Scene scores are averaged with equal weight. A dataset with missing scenes is marked and never compared with the paper.
All scenes of a variant must come from the same settings; the script stops if they do not. To see a dataset mean with one
scene trained differently, name that scene: --replace llff/fern=other_output_root. The table then says so.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"mipnerf360": "Mip-NeRF 360", "lerf": "LeRF", "llff": "LLFF", "3dovs": "3DOVS"}


# settings that may differ between the scenes of one variant: where things are, and which views or objects a scene has
PER_SCENE = {"source_path", "model_path", "images", "test_list", "port", "ip", "base_path", "prep_path", "masks", "output", "model",
             "gt_masks", "gt_masks_extracted", "id_map", "git_commit", "git_modified", "finished", "inputs"}

# base settings that bases made before they existed do not record
OPTIONAL = {"opacity_decay": 1.0, "near_plane": 0.2}


def stages(result):
    """The configs of all stages behind one metrics file, by stage name."""
    config = result["config"]
    model = config["inputs"]["model"]
    found = {"evaluate": config, "base": config["inputs"]["base"]}
    if "prep" in model["inputs"]:
        return {**found, "finetune": model, "prepare": model["inputs"]["prep"]}
    return {**found, "prepare": model}


def describe(results, variant):
    """One line on commits and settings; raises if two scenes were made with different settings."""
    commits, settings = {}, {}
    for scene, result in results.items():
        for stage, config in stages(result).items():
            commits.setdefault(stage, set()).add((config["git_commit"] or "unknown")[:7] + ("+changes" if config["git_modified"] else ""))
            own = {**(OPTIONAL if stage == "base" else {}), **{k: v for k, v in config.items() if k not in PER_SCENE}}
            first, reference = settings.setdefault(stage, (scene, own))
            if own != reference:
                keys = sorted(k for k in {*own, *reference} if own.get(k) != reference.get(k))
                raise ValueError(f"{variant}: {stage} of {scene} and {first} differ in {keys}")
    base = settings["base"][1]
    decay = f", opacity decay {base['opacity_decay']} instead of resets" if base.get("opacity_decay", 1.0) != 1.0 else ""
    near = f", near plane {base['near_plane']}" if base.get("near_plane", 0.2) != 0.2 else ""
    return (f"Seed {base['seed']}, {'absolute' if base['abs_grad'] else 'signed'} densification gradients{decay}{near}. Commits: "
            + ", ".join(f"{stage} {'/'.join(sorted(commits[stage]))}" for stage in ("base", "prepare", "finetune", "evaluate") if stage in commits) + ".")


def scores(result, family):
    """Acc, IoU and BIoU of one metrics file; older metrics files nest them one level deeper, under "paper"."""
    summary = result["summary"][family]
    summary = summary.get("paper", summary)
    return [summary[m] for m in ("acc", "iou", "biou")]


def cell(values):
    return " / ".join(f"{100 * v:.1f}" for v in values)


def main(args):
    datasets = json.loads((ROOT / "configs" / "datasets.json").read_text())
    paper = json.loads((ROOT / "configs" / "paper_results.json").read_text())
    replaced = dict(r.split("=", 1) for r in args.replace)
    unknown = set(replaced) - {f"{d}/{s}" for d, c in datasets.items() for s in c["scenes"]}
    if unknown:
        raise ValueError(f"not a scene: {sorted(unknown)}")
    lines = ["Acc / IoU / BIoU in percent.", ""]
    for variant in args.variants:
        loaded = {d: {} for d in datasets}
        for dataset, config in datasets.items():
            for scene in config["scenes"]:
                path = Path(replaced.get(f"{dataset}/{scene}", args.output_root)) / dataset / scene / f"metrics_{variant}.json"
                if path.exists():
                    loaded[dataset][scene] = json.loads(path.read_text())
        if not any(loaded.values()):
            lines += [f"## {variant}", "", "No results.", ""]
            continue
        everything = {f"{d}/{s}": r for d, results in loaded.items() for s, r in results.items()}
        regular = {k: r for k, r in everything.items() if k not in replaced} or everything
        about = describe(regular, variant)
        reference = {**OPTIONAL, **{k: v for k, v in stages(next(iter(regular.values())))["base"].items() if k not in PER_SCENE}}
        for k in sorted(set(replaced) & set(everything)):
            base = {**OPTIONAL, **stages(everything[k])["base"]}
            changed = sorted(n for n in {*base, *reference} - PER_SCENE if base.get(n) != reference.get(n))
            about += f" **{k} comes from {Path(replaced[k]).name}:** base " + (", ".join(f"{n} {base.get(n)}" for n in changed) or "with the same settings") + "."
        lines += [f"## {variant}", "", about, "", "| Dataset | Scene | Extracted | Rendered | PSNR | Gaussians |", "|---|---|---|---|---|---|"]
        for dataset, config in datasets.items():
            results = loaded[dataset]
            if not results:
                continue
            table = {s: [scores(r, f) for f in ("extracted", "rendered")] for s, r in results.items()}
            if args.per_scene:
                for s, r in results.items():
                    lines.append(f"| {NAMES[dataset]} | {s} | " + " | ".join(map(cell, table[s])) + f" | {r['psnr']:.2f} | {r['gaussians']:,} |")
            count = f"{len(results)}/{len(config['scenes'])}"
            mean = np.mean(list(table.values()), 0)
            psnr = np.mean([r["psnr"] for r in results.values()])
            lines.append(f"| **{NAMES[dataset]}** | **mean of {count}** | " + " | ".join(f"**{cell(m)}**" for m in mean) + f" | **{psnr:.2f}** | |")
            target = paper.get(variant, {}).get(dataset)
            if target and len(results) == len(config["scenes"]):
                fmt = lambda v: " / ".join(f"{x:.1f}" for x in v) if v else "-"
                lines.append(f"| {NAMES[dataset]} | paper | {fmt(target.get('extracted'))} | {fmt(target.get('rendered'))} | {target.get('psnr', '-')} | |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--variants", nargs="+", default=["full"])
    parser.add_argument("--per_scene", action="store_true")
    parser.add_argument("--replace", nargs="*", default=[], metavar="DATASET/SCENE=OUTPUT_ROOT")
    parser.add_argument("--markdown")
    main(parser.parse_args())
