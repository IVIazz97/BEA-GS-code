"""Remove the lens distortion of a COLMAP scene, and of its masks.

    python scripts/undistort_scene.py --source data/llff/fern --output data_undistorted/llff/fern \
        --masks masks/llff/sam2/fern --masks_output masks_undistorted/llff/sam2/fern

Gaussian splatting renders with a pinhole camera, but scenes such as LLFF have SIMPLE_RADIAL cameras. This script resamples
the images to a pinhole camera with the focal length of the COLMAP model. The new image has the largest size without empty
borders, by the rule of COLMAP's image_undistorter. The poses and the points do not change. Use the largest images you have.

Masks (C, H, W) of the original images are resampled in the same way. A mask that was drawn on the undistorted image and then
stretched to the original size must be named with --only_resize. In the LLFF benchmark this is the input mask of the image with
ground truth, one per scene.
"""
import argparse
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np

SIMPLE_RADIAL, PINHOLE = 2, 1


def read_camera(path):
    """Width, height, focal length, principal point and radial parameter of a model with one SIMPLE_RADIAL camera."""
    data = Path(path).read_bytes()
    count, camera_id, model, width, height = struct.unpack_from("<QiiQQ", data)
    if count != 1 or model != SIMPLE_RADIAL:
        raise ValueError(f"{path}: expected one SIMPLE_RADIAL camera")
    return camera_id, width, height, struct.unpack_from("<4d", data, 32)


def distort(x, y, k):
    factor = 1 + k * (x * x + y * y)
    return x * factor, y * factor


def undistort_points(x, y, k):
    """Inverse of `distort`, by fixed-point iteration on the radius."""
    u, v = x, y
    for _ in range(100):
        factor = 1 + k * (u * u + v * v)
        u, v = x / factor, y / factor
    return u, v


def pinhole_size(width, height, f, cx, cy, k):
    """Size of the undistorted image without empty borders, like COLMAP's UndistortCamera with blank_pixels = 0."""
    rows, columns = np.arange(height) + 0.5, np.arange(width) + 0.5
    column = lambda x: f * undistort_points((x - cx) / f, (rows - cy) / f, k)[0] + cx
    row = lambda y: f * undistort_points((columns - cx) / f, (y - cy) / f, k)[1] + cy
    left, right = column(0.5).max(), column(width - 0.5).min()
    top, bottom = row(0.5).max(), row(height - 0.5).min()
    scale_x = 1 / max(cx / (cx - left), (width - 0.5 - cx) / (right - cx))
    scale_y = 1 / max(cy / (cy - top), (height - 0.5 - cy) / (bottom - cy))
    return int(max(1, np.clip(scale_x, 0.2, 2) * width)), int(max(1, np.clip(scale_y, 0.2, 2) * height))


def sampling_map(new_size, camera, image_size):
    """For every pixel of the undistorted image, the position in an input image of `image_size` (OpenCV pixel centres)."""
    width, height, (f, cx, cy, k) = camera
    new_width, new_height = new_size
    u, v = np.meshgrid(np.arange(new_width) + 0.5, np.arange(new_height) + 0.5)
    x, y = distort((u - cx * new_width / width) / f, (v - cy * new_height / height) / f, k)
    sx, sy = image_size[0] / width, image_size[1] / height
    return ((f * x + cx) * sx - 0.5).astype(np.float32), ((f * y + cy) * sy - 0.5).astype(np.float32)


def strip_observations(data):
    """images.bin without the 2D points, which belong to the distorted images."""
    count, position, out = struct.unpack_from("<Q", data)[0], 8, [data[:8]]
    for _ in range(count):
        end = data.index(b"\0", position + 64) + 1
        points = struct.unpack_from("<Q", data, end)[0]
        out += [data[position:end], struct.pack("<Q", 0)]
        position = end + 8 + 24 * points
    return b"".join(out)


def main(args):
    source, output = Path(args.source), Path(args.output)
    camera_id, width, height, (f, cx, cy, k) = read_camera(source / "sparse/0/cameras.bin")
    camera = (width, height, (f, cx, cy, k))
    size = pinhole_size(width, height, f, cx, cy, k)
    (output / "sparse/0").mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)

    maps = {}
    for file in sorted((source / args.images).iterdir()):
        image = cv2.imread(str(file), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            continue
        if image.shape[:2] != (height, width):
            raise ValueError(f"{file}: size {image.shape[1]}x{image.shape[0]}, but the camera has {width}x{height}; use the full-size images")
        maps.setdefault(image.shape, sampling_map(size, camera, (width, height)))
        result = cv2.remap(image, *maps[image.shape], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(output / "images" / file.name), result, [cv2.IMWRITE_JPEG_QUALITY, 98])

    if args.masks:
        missing = [n for n in args.only_resize if not (Path(args.masks) / f"{n}.npy").exists()]
        if missing:
            raise FileNotFoundError(f"no mask for {missing}")
        Path(args.masks_output).mkdir(parents=True, exist_ok=True)
        for file in sorted(Path(args.masks).glob("*.npy")):
            masks = np.load(file)
            if masks.shape[1:] == size[::-1]:
                raise ValueError(f"{file} already has the undistorted size")
            masks_float = [(m > 0).astype(np.float32) for m in masks]
            if file.stem in args.only_resize:
                result = [cv2.resize(m, size, interpolation=cv2.INTER_LINEAR) >= 0.5 for m in masks_float]
            else:
                positions = sampling_map(size, camera, masks.shape[:0:-1])
                result = [cv2.remap(m, *positions, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) >= 0.5 for m in masks_float]
            np.save(Path(args.masks_output) / file.name, np.stack(result).astype(masks.dtype))

    shutil.copyfile(source / "sparse/0/points3D.bin", output / "sparse/0/points3D.bin")
    (output / "sparse/0/images.bin").write_bytes(strip_observations((source / "sparse/0/images.bin").read_bytes()))
    (output / "sparse/0/cameras.bin").write_bytes(struct.pack(
        "<QiiQQ4d", 1, camera_id, PINHOLE, *size, f, f, cx * size[0] / width, cy * size[1] / height))
    print(f"{source}: {width}x{height} with k = {k:.4f} -> {size[0]}x{size[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="COLMAP scene")
    parser.add_argument("--output", required=True, help="new scene")
    parser.add_argument("--images", default="images", help="folder with the full-size images")
    parser.add_argument("--masks", help="folder of .npy masks drawn on the original images")
    parser.add_argument("--masks_output")
    parser.add_argument("--only_resize", nargs="*", default=[], metavar="IMAGE", help="images whose mask is already undistorted")
    main(parser.parse_args())
