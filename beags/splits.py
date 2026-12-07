"""Train / test split of a COLMAP scene by image name."""
from pathlib import Path


def read_test_names(path):
    """Names of the test images: the lines of a text file, or the file stems of a folder (e.g. the GT masks)."""
    path = Path(path)
    if path.is_dir():
        names = {f.name.split(".")[0] for f in path.iterdir() if f.suffix == ".npy"}
    else:
        names = {line.strip().split(".")[0] for line in path.read_text().splitlines() if line.strip()}
    if not names:
        raise ValueError(f"no test image names found in {path}")
    return names


def is_test_view(names, hold=8, test_names=None):
    """One boolean per entry of the sorted list `names`.

    With `test_names`, exactly those images are held out. Otherwise every `hold`-th image is, together with
    images whose name starts with "test" (the annotated LeRF views).
    """
    names = list(names)
    if names != sorted(names):
        raise ValueError("image names must be sorted")
    if test_names is not None:
        unknown = set(test_names) - set(names)
        if unknown:
            raise ValueError(f"test images that are not in the scene: {sorted(unknown)}")
        return [n in test_names for n in names]
    return [i % hold == 0 or n.startswith("test") for i, n in enumerate(names)]
