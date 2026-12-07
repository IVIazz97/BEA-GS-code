"""Create a writable view of a read-only COLMAP scene.

Image folders are linked, the files of sparse/0 are copied, so the loader can write points3D.ply
without touching the original data. Example:

    python scripts/stage_scene.py --source /data/garden --output /work/garden
    python scripts/stage_scene.py --source /data/table --output /work/table \
        --alias 30.jpg=IMG_20230412_214716.jpg --alias 31.jpg=IMG_20230412_214719.jpg
"""
import argparse
import shutil
from pathlib import Path


def stage_scene(source, output, aliases=None):
    """Link the images of `source` into `output`. `aliases` maps a file name on disk to the name COLMAP uses."""
    source, output, aliases = Path(source).resolve(), Path(output), dict(aliases or {})
    sparse = source / "sparse" / "0"
    if not sparse.is_dir():
        raise FileNotFoundError(f"no COLMAP model in {sparse}")
    if output.resolve() == source or source in output.resolve().parents:
        raise ValueError("the output folder must be outside the source scene")

    (output / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    for file in sparse.iterdir():
        target = output / "sparse" / "0" / file.name
        if file.is_file() and not target.exists():
            shutil.copyfile(file, target)

    image_dirs = [d for d in sorted(source.iterdir()) if d.is_dir() and d.name.startswith("images")]
    if not image_dirs:
        raise FileNotFoundError(f"no image folder in {source}")
    for folder in image_dirs:
        target = output / folder.name
        if not aliases:
            if not target.exists():
                target.symlink_to(folder)
            continue
        target.mkdir(exist_ok=True)
        files = {f.name: f for f in folder.iterdir() if f.is_file()}
        missing = set(aliases) - set(files)
        if missing:
            raise FileNotFoundError(f"alias source not in {folder}: {sorted(missing)}")
        for name, file in files.items():
            link = target / aliases.get(name, name)
            if not link.exists():
                link.symlink_to(file)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--alias", action="append", default=[], metavar="ON_DISK=COLMAP_NAME")
    args = parser.parse_args()
    print(stage_scene(args.source, args.output, dict(a.split("=", 1) for a in args.alias)))
