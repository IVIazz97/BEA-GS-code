"""What prepare.py, finetune.py and evaluate.py share: loading the base model and the folder layout.

    <base>/    written by train.py, never changed afterwards
    <prep>/    pixel_labels/<image>.npy, gaussian_labels.npy, cloud.npz, summary.json
    <finetune>/point_cloud/iteration_<n>/point_cloud.ply, gaussian_labels.npy, log.json

Every stage writes config.json as its last file, so that the file also marks a finished stage.
"""
import json
import subprocess
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import torch

from arguments import PipelineParams
from scene import GaussianModel, Scene


def write_config(folder, args):
    root = Path(__file__).resolve().parents[1]

    def git(*command):
        result = subprocess.run(["git", "-C", str(root), *command], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    config = {**vars(args), "git_commit": git("rev-parse", "HEAD"), "git_modified": bool(git("status", "--porcelain", "-uno"))}
    (Path(folder) / "config.json").write_text(json.dumps(config, indent=1, default=str))


def read_model_args(base_path):
    """Model arguments of the base run, from the cfg_args file that train.py writes."""
    args = eval((Path(base_path) / "cfg_args").read_text(), {"__builtins__": {}, "Namespace": Namespace})
    args.model_path = str(base_path)
    if not args.eval:
        raise ValueError("the base model was trained without --eval, so it has no held-out views")
    return args


def default_pipeline():
    return PipelineParams(ArgumentParser())


def load_base(base_path, iteration=30_000, data_device="cuda"):
    """Scene and Gaussians of a finished base run. Nothing is written to the base folder."""
    args = read_model_args(base_path)
    args.data_device = data_device
    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(args, gaussians, load_iteration=iteration, shuffle=False)
    train, test = ({c.image_name for c in cams} for cams in (scene.getTrainCameras(), scene.getTestCameras()))
    if not train or not test or train & test:
        raise ValueError("training and test views must be non-empty and disjoint")
    prepare_for_training(gaussians, scene.cameras_extent)
    return scene, gaussians


def prepare_for_training(gaussians, extent):
    # load_ply leaves both untouched; a zero learning-rate scale would silently freeze all positions
    if not extent > 0:
        raise ValueError("the scene extent must be positive")
    gaussians.spatial_lr_scale = extent
    gaussians.max_radii2D = torch.zeros(gaussians.get_xyz.shape[0], device="cuda")


class PixelLabels:
    """Reads the pixel labels of a prepared scene as int32 (H, W) tensors on the CPU."""

    def __init__(self, prep_path):
        self.folder = Path(prep_path) / "pixel_labels"

    def save(self, name, labels):
        self.folder.mkdir(parents=True, exist_ok=True)
        np.save(self.folder / f"{name}.npy", labels.cpu().numpy().astype(np.int8))

    def __call__(self, name):
        return torch.from_numpy(np.load(self.folder / f"{name}.npy").astype(np.int32))
