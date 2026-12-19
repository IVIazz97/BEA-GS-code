import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from undistort_scene import distort, pinhole_size, sampling_map, strip_observations, undistort_points


@pytest.mark.parametrize("k", [-0.03, 0.0, 0.04])
def test_undistort_points_inverts_distort(k):
    x, y = np.meshgrid(np.linspace(-0.7, 0.7, 15), np.linspace(-0.5, 0.5, 11))
    np.testing.assert_allclose(undistort_points(*distort(x, y, k), k), (x, y), atol=1e-12)


def test_no_distortion_changes_nothing():
    size = pinhole_size(400, 300, 350.0, 200.0, 150.0, 0.0)
    # COLMAP's rule measures to the centre of the border pixels, which costs one pixel, and rounds down
    assert 398 <= size[0] <= 400 and 298 <= size[1] <= 300
    u, v = sampling_map((400, 300), (400, 300, (350.0, 200.0, 150.0, 0.0)), (400, 300))
    np.testing.assert_allclose(u[7], np.arange(400), atol=1e-3)
    np.testing.assert_allclose(v[:, 9], np.arange(300), atol=1e-3)


def test_new_image_has_no_empty_border():
    camera = (4032, 3024, (3428.5, 2016.0, 1512.0, 0.0374))
    size = pinhole_size(*camera[:2], *camera[2])
    assert size == (3954, 2965)  # size of the LLFF ground truth of `leaves`
    u, v = sampling_map(size, camera, camera[:2])
    assert u.min() > -1.5 and v.min() > -1.5 and u.max() < 4032.5 and v.max() < 3024.5


def test_strip_observations_keeps_poses_and_names():
    def record(i, name, points):
        return struct.pack("<i7di", i, *range(7), 1) + name + b"\0" + struct.pack("<Q", points)
    data = struct.pack("<Q", 2) + record(1, b"a.jpg", 2) + bytes(48) + record(2, b"b.jpg", 0)
    assert strip_observations(data) == struct.pack("<Q", 2) + record(1, b"a.jpg", 0) + record(2, b"b.jpg", 0)
