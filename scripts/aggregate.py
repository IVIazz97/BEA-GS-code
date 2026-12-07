"""Collect metrics_<variant>.json of all scenes into one Markdown table next to the paper values.

    python scripts/aggregate.py --output_root output --variants baseline full --markdown results.md

Scene scores are averaged with equal weight. A dataset with missing scenes is marked and never compared with the paper.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"mipnerf360": "Mip-NeRF 360", "lerf": "LeRF", "llff": "LLFF", "3dovs": "3DOVS"}


def cell(values):
    return " / ".join(f"{100 * v:.1f}" for v in values)


def main(args):
    datasets = json.loads((ROOT / "configs" / "datasets.json").read_text())
    paper = json.loads((ROOT / "configs" / "paper_results.json").read_text())
    lines = ["Acc / IoU / BIoU in percent. Rule *paper*: views with extracted GT, absent objects count. Rule *strict*: all GT views, absent objects skipped.", ""]
    for variant in args.variants:
        lines += [f"## {variant}", "", "| Dataset | Scene | Extracted (paper) | Extracted (strict) | Rendered (paper) | Rendered (strict) | PSNR | Gaussians |", "|---|---|---|---|---|---|---|---|"]
        for dataset, config in datasets.items():
            results = {}
            for scene in config["scenes"]:
                path = Path(args.output_root) / dataset / scene / f"metrics_{variant}.json"
                if path.exists():
                    results[scene] = json.loads(path.read_text())
            if not results:
                continue
            table = {s: [[r["summary"][f][rule][m] for m in ("acc", "iou", "biou")] for f in ("extracted", "rendered") for rule in ("paper", "strict")]
                     for s, r in results.items()}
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
                lines.append(f"| {NAMES[dataset]} | paper | {fmt(target.get('extracted'))} | | {fmt(target.get('rendered'))} | | {target.get('psnr', '-')} | |")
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
    parser.add_argument("--markdown")
    main(parser.parse_args())
