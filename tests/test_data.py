import numpy as np
import pytest
import torch

from beags.id_map import match_ids
from beags.masks import MaskFolder, boundary_weight, pixel_labels, resize_mask
from beags.metrics import average, mask_boundary, score_pair
from beags.splits import is_test_view, read_test_names
from scripts.stage_scene import stage_scene


# --- splits ---------------------------------------------------------------------------------------------------------

def test_every_eighth_and_named_test_views():
    names = [f"frame_{i:02d}" for i in range(17)] + ["test_0", "test_1"]
    held = [n for n, t in zip(names, is_test_view(names)) if t]
    assert held == ["frame_00", "frame_08", "frame_16", "test_0", "test_1"]


def test_explicit_test_list(tmp_path):
    for n in ("b", "d"):
        np.save(tmp_path / f"{n}.npy", np.zeros(1))
    (tmp_path / "b_visualized.png").touch()
    names = read_test_names(tmp_path)
    assert is_test_view(["a", "b", "c", "d"], test_names=names) == [False, True, False, True]
    with pytest.raises(ValueError, match="not in the scene"):
        is_test_view(["a", "b"], test_names=names)
    with pytest.raises(ValueError, match="sorted"):
        is_test_view(["b", "a"])


# --- masks ----------------------------------------------------------------------------------------------------------

def test_pixel_labels_rule():
    mask = np.zeros((4, 1, 6), np.float32)
    mask[0] = 1.0                                   # background is never compared
    mask[1, 0] = [0.5, 0.51, 0.6, 0.9, 0.0, 0.7]
    mask[2, 0] = [0.0, 0.00, 0.6, 0.8, 0.0, 0.8]
    mask[3, 0] = [0.0, 0.00, 0.0, 0.0, 1.0, 0.8]
    labels = pixel_labels(mask)
    assert labels.dtype == torch.int32
    assert labels[0].tolist() == [0, 1, 1, 1, 3, 2]  # 0.5 is not enough; ties go to the lowest channel


def test_resize_keeps_binary_masks_binary():
    mask = np.zeros((2, 40, 60), bool)
    mask[1, 10:30, 20:50] = True
    out = resize_mask(mask, 30, 20)
    assert out.shape == (2, 20, 30) and out.dtype == np.uint8 and set(np.unique(out)) == {0, 1}
    assert out[1, 5:15, 10:25].all() and out[1].sum() == 150
    with pytest.raises(ValueError):
        resize_mask(np.full((1, 2, 2), 255, np.uint8), 2, 2)
    with pytest.raises(ValueError):
        resize_mask(np.full((1, 2, 2), np.nan, np.float32), 2, 2)


def test_mask_folder_reads_the_label_count_once(tmp_path):
    np.save(tmp_path / "a.npy", np.zeros((3, 4, 4), bool))
    folder = MaskFolder(tmp_path)
    assert folder.num_labels == 3 and "a" in folder and "b" not in folder
    np.save(tmp_path / "b.npy", np.zeros((4, 4, 4), bool))
    with pytest.raises(ValueError, match="channel counts"):
        MaskFolder(tmp_path)


def test_boundary_weight_matches_brute_force():
    labels = torch.randint(-1, 3, (12, 15), generator=torch.Generator().manual_seed(0)).int()
    labels[:, 8:] = 2
    weight = boundary_weight(labels, 0.1)
    for y in range(12):
        for x in range(15):
            around = labels[max(0, y - 1):y + 2, max(0, x - 1):x + 2].flatten().tolist()
            edge = labels[y, x] != -1 and any(v not in (-1, int(labels[y, x])) for v in around)
            assert weight[y, x] == pytest.approx(0.1 if edge else 1.0)
    assert (boundary_weight(labels, 1.0) == 1).all()


# --- metrics --------------------------------------------------------------------------------------------------------

def test_score_pair_known_values():
    gt, pred = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
    gt[20:60, 20:60] = True
    pred[20:60, 30:70] = True
    s = score_pair(pred, gt)
    assert s["iou"] == pytest.approx(1200 / 2000) and s["acc"] == pytest.approx(1 - 800 / 10000)
    assert s["gt_pixels"] == s["pred_pixels"] == 1600
    # 2 percent of the diagonal is 3 pixels
    assert mask_boundary(gt).sum() == 40 ** 2 - 34 ** 2
    same = score_pair(gt, gt)
    assert (same["acc"], same["iou"], same["biou"]) == (1, 1, 1)


def test_boundary_includes_the_image_border():
    assert mask_boundary(np.ones((100, 100), bool)).sum() == 100 ** 2 - 94 ** 2


def test_averaging_rules():
    empty, full = np.zeros((50, 50), bool), np.zeros((50, 50), bool)
    full[10:30, 10:30] = True
    half = full.copy()
    half[20:] = False
    rows = [
        {**score_pair(full, full), "has_extracted_gt": True},
        {**score_pair(empty, empty), "has_extracted_gt": True},
        {**score_pair(full, empty), "has_extracted_gt": True},
        {**score_pair(half, full), "has_extracted_gt": False},
    ]
    assert average(rows, "paper")["iou"] == pytest.approx(2 / 3) and average(rows, "paper")["pairs"] == 3
    assert average(rows, "strict")["iou"] == pytest.approx(0.75) and average(rows, "strict")["pairs"] == 2
    with pytest.raises(ValueError):
        average(rows[1:3], "strict")


# --- id matching ----------------------------------------------------------------------------------------------------

def test_match_ids_with_permutation_and_duplicate_channel():
    raw = np.zeros((5, 20, 20), np.uint8)
    raw[1, :5], raw[2, 5:10], raw[3, 5:10], raw[4, 10:15] = 1, 1, 1, 1      # channels 2 and 3 are duplicates
    gt = np.stack([np.zeros((20, 20)), raw[4], raw[2], raw[1]]).astype(np.uint8)
    assert match_ids([gt], [pixel_labels(raw)], 5) == {1: 4, 2: 2, 3: 1}
    gt[1] = 0
    gt[1, 17:] = 1
    with pytest.raises(ValueError, match="unreliable"):
        match_ids([gt], [pixel_labels(raw)], 5)


# --- staging --------------------------------------------------------------------------------------------------------

def test_stage_scene(tmp_path):
    src = tmp_path / "src"
    (src / "sparse" / "0").mkdir(parents=True)
    (src / "sparse" / "0" / "cameras.bin").write_bytes(b"x")
    (src / "images").mkdir()
    (src / "images" / "30.jpg").write_bytes(b"i")
    out = stage_scene(src, tmp_path / "plain")
    (out / "sparse" / "0" / "points3D.ply").touch()
    assert not (src / "sparse" / "0" / "points3D.ply").exists()
    out = stage_scene(src, tmp_path / "alias", {"30.jpg": "IMG.jpg"})
    assert (out / "images" / "IMG.jpg").read_bytes() == b"i" and not (out / "images" / "30.jpg").exists()
    with pytest.raises(FileNotFoundError):
        stage_scene(src, tmp_path / "bad", {"99.jpg": "IMG.jpg"})
