# BEA-GS: BEyond RAdiance Supervision in 3DGS for Precise Object Extraction

CVPR 2026 | [Paper (arXiv 2605.09662)](https://arxiv.org/abs/2605.09662) | [Project page](https://iviazz97.github.io/bea-gs/)

BEA-GS takes a trained [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) scene and object masks for its training images, gives every Gaussian one object label, and refines the Gaussians for 3,000 iterations. An object is extracted by selecting the Gaussians with its label.

This repository is our reimplementation of BEA-GS on top of the public 2DGS code; it is not the code that produced the numbers in the paper. The BEA-GS stage is the same as in the paper. The base 2DGS training and the LLFF data differ, as [listed below](#changes-to-the-setup-of-the-paper).

## Method in short

| Stage | Script | What it does |
|---|---|---|
| Base | `train.py` | 2DGS for 30,000 iterations with the depth distortion and normal losses |
| Prepare | `prepare.py` | corrects the masks by multi-view reprojection, votes one label per Gaussian, builds a labelled point cloud of the visible object surfaces |
| Finetune | `finetune.py` | 3,000 iterations with two extra losses: the **2D boundary loss** (weight of wrongly labelled Gaussians in a pixel) and the **3D occupancy loss** (parts of a Gaussian that reach outside the voxels of its object) |
| Evaluate | `evaluate.py` | accuracy, IoU and Boundary IoU of rendered and extracted objects, and PSNR on held-out views |

## Installation

You need an NVIDIA GPU, a CUDA 12 toolkit with `nvcc`, and gcc 12. Tested with Python 3.10.

```bash
git clone --recursive <this repository> BEA-GS && cd BEA-GS
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn
pytest tests          # needs a GPU for the rasterizer tests; they are skipped without one
```

The rasterizer in `submodules/` is [diff-surfel-rasterization](https://github.com/hbb1/diff-surfel-rasterization) (commit `7bdbd51`) with three additions: a boundary channel, optional absolute densification gradients, and a configurable near plane (default 0.2, the fixed value of the public version).

## Data

```
<data_root>/<dataset>/<scene>/         COLMAP scene: images/ (or images_4/) and sparse/0/
<mask_root>/<dataset>/sam2/<scene>/                 input masks, one per training image
<mask_root>/<dataset>/gt_masks/<scene>/             ground truth of the visible object pixels
<mask_root>/<dataset>/gt_masks_extracted/<scene>/   ground truth of the whole object, without occluders
```

A mask file is `<image name without extension>.npy` with shape `(C, H, W)` and values 0 or 1. Channel 0 is the background and channel `k` is object `k`. An object must keep the same channel in all images. Masks are resized to the training resolution. The dataset names and scene lists are in [configs/datasets.json](configs/datasets.json).

Download the scenes of Mip-NeRF 360, LeRF, LLFF and 3DOVS from their authors. The input masks (made with SAM2) and the ground truth are in [masks_datasets.zip](https://drive.google.com/file/d/1OUYWViKhz6WwoV9lcTbOwNP-SKTcWzdo/view?usp=sharing) (3.2 GB); all results here use these masks. There is no script to create masks; any masks in the format above work.

Resolutions, as in the paper: Mip-NeRF 360 downsampled by 4 (`images_4`), LeRF at its original resolution, LLFF and 3DOVS resized to a width of 1600 pixels. 2DGS does this by default for images wider than 1600 pixels, so no flag is needed.

### LLFF without lens distortion

Needed only for the **LLFF undist.** results ([why](#changes-to-the-setup-of-the-paper)). The COLMAP models of LLFF have SIMPLE_RADIAL cameras, while 2DGS renders with a pinhole camera. This script warps the images and the input masks of one scene to a pinhole camera:

```bash
python scripts/undistort_scene.py --source $DATA_ROOT/llff/fern --output $DATA_ROOT_UND/llff/fern \
    --masks $MASK_ROOT/llff/sam2/fern --masks_output $MASK_ROOT_UND/llff/sam2/fern \
    --only_resize $(ls $MASK_ROOT/llff/gt_masks/fern | sed 's/.npy$//')
```

Link or copy `gt_masks` and `gt_masks_extracted` unchanged into the new mask root; they were drawn on undistorted images. `--only_resize` names the image with ground truth: its input mask was drawn on the undistorted image and stretched to the original size, so it is only resized back. Use the new folders as `$DATA_ROOT` and `$MASK_ROOT` for LLFF.

### Writable scenes

The loader writes `sparse/0/points3D.ply` into the scene. For read-only data, `scripts/stage_scene.py` creates a writable copy with linked images. The 3DOVS scene `table` always needs it, because two of its images have other names on disk than in the COLMAP model; see the docstring of the script.

## Run one scene

```bash
OUT=output/garden
python train.py -s $DATA_ROOT/mipnerf360/garden -i images_4 -m $OUT/base --eval --lambda_dist 100 --lambda_normal 0.05 --opacity_decay 0.999
python prepare.py  --base_path $OUT/base --masks $MASK_ROOT/mipnerf360/sam2/garden --prep_path $OUT/prep
python finetune.py --base_path $OUT/base --prep_path $OUT/prep --output $OUT/finetuned
python evaluate.py --base_path $OUT/base --model $OUT/finetuned --output $OUT/metrics.json \
    --gt_masks $MASK_ROOT/mipnerf360/gt_masks/garden --gt_masks_extracted $MASK_ROOT/mipnerf360/gt_masks_extracted/garden
```

Pass both `--lambda` values: the 2DGS default for the distortion loss is 0. `--opacity_decay 0.999` replaces the opacity reset of 2DGS; without it, the base training is that of public 2DGS.

These commands are for a Mip-NeRF 360 scene; for the other datasets, leave out `-i images_4`. 3DOVS needs two more arguments:

- `train.py --test_list $MASK_ROOT/3dovs/gt_masks/<scene>`: in 3DOVS, the held-out views are the images with ground truth, not every 8th image.
- `evaluate.py --id_map '<map>'`: in 3DOVS, the input masks do not list the objects in the same order as the ground truth, so the two have to be matched. [configs/id_maps.json](configs/id_maps.json) has the match of every scene; for `bed` it is `{"1": 1, "2": 4, "3": 2, "4": 3}`, i.e. ground-truth object 2 is object 4 of the input masks.

`scripts/reproduce.py` (next section) adds both.

The output is `finetuned/point_cloud/iteration_3000/point_cloud.ply` and `finetuned/gaussian_labels.npy`, one label per Gaussian in the same order. Object `k` is the set of Gaussians with label `k`. `prepare.py` writes previews of the masks before and after reprojection to `prep/previews/`.

## Reproduce the benchmark

```bash
# one scene: baseline (2DGS with labels voted from the input masks, without BEA-GS) and full (BEA-GS)
python scripts/reproduce.py --dataset mipnerf360 --scene garden --data_root $DATA_ROOT --mask_root $MASK_ROOT \
    --output_root $OUTPUT_ROOT --variants baseline full --opacity_decay 0.999
# table over all finished scenes, next to the paper values
python scripts/aggregate.py --output_root $OUTPUT_ROOT --variants baseline full --per_scene
```

Finished stages are skipped. The script stops if a finished stage was made with other settings, so every configuration needs its own output root. Parallel runs on one machine need different `--port` values.

For the [Results](#results), run every scene of [configs/datasets.json](configs/datasets.json) this way, and LLFF twice, once for each LLFF column: with the original images and with the images [without lens distortion](#llff-without-lens-distortion), each in its own output root. For `room` (Mip-NeRF 360), run four seeds and keep the one chosen as described [below](#changes-to-the-setup-of-the-paper). [docs/results.md](docs/results.md) lists the commands.

## Results

BEA-GS, Acc / IoU / BIoU in percent, mean over the scenes of a dataset. *Extracted* scores an object's Gaussians rendered alone against the whole object; *Rendered* scores the object in the full scene against its visible pixels ([details](#evaluation-protocol)). One run per scene with the same settings for all scenes; for `room` (Mip-NeRF 360), one of four runs, chosen as [described below](#changes-to-the-setup-of-the-paper). **LLFF** uses the original images, **LLFF undist.** the images [without lens distortion](#llff-without-lens-distortion). The paper used the original images.

<table>
<tr><th rowspan="2" align="left">Extracted</th><th colspan="3">Mip-NeRF 360</th><th colspan="3">LeRF</th><th colspan="3">LLFF</th><th colspan="3">LLFF undist.</th><th colspan="3">3DOVS</th></tr>
<tr><th>Acc</th><th>IoU</th><th>BIoU</th><th>Acc</th><th>IoU</th><th>BIoU</th><th>Acc</th><th>IoU</th><th>BIoU</th><th>Acc</th><th>IoU</th><th>BIoU</th><th>Acc</th><th>IoU</th><th>BIoU</th></tr>
<tr><td align="left">BEA-GS (paper)</td><td>99.1</td><td>92.0</td><td>85.8</td><td>99.2</td><td>89.4</td><td>83.6</td><td>98.6</td><td>93.0</td><td>80.7</td><td>–</td><td>–</td><td>–</td><td>99.7</td><td>93.2</td><td>87.3</td></tr>
<tr><td align="left">BEA-GS (this code)</td><td>99.1</td><td>92.0</td><td>85.6</td><td>99.2</td><td>89.4</td><td>83.8</td><td>98.6</td><td>93.0</td><td>79.3</td><td>99.0</td><td>95.0</td><td>83.6</td><td>99.8</td><td>94.4</td><td>89.0</td></tr>
</table>

<table>
<tr><th rowspan="2" align="left">Rendered</th><th colspan="3">Mip-NeRF 360</th><th colspan="3">LeRF</th><th colspan="3">LLFF</th><th colspan="3">LLFF undist.</th><th colspan="3">3DOVS</th></tr>
<tr><th>Acc</th><th>IoU</th><th>BIoU</th><th>Acc</th><th>IoU</th><th>BIoU</th><th>Acc</th><th>IoU</th><th>BIoU</th><th>Acc</th><th>IoU</th><th>BIoU</th><th>Acc</th><th>IoU</th><th>BIoU</th></tr>
<tr><td align="left">BEA-GS (paper)</td><td>99.2</td><td>89.8</td><td>85.3</td><td>99.8</td><td>92.0</td><td>88.5</td><td>98.5</td><td>92.4</td><td>82.9</td><td>–</td><td>–</td><td>–</td><td>99.8</td><td>93.7</td><td>87.8</td></tr>
<tr><td align="left">BEA-GS (this code)</td><td>99.2</td><td>91.9</td><td>86.0</td><td>99.8</td><td>91.8</td><td>88.6</td><td>98.5</td><td>92.3</td><td>80.8</td><td>99.0</td><td>95.1</td><td>85.7</td><td>99.8</td><td>94.6</td><td>89.1</td></tr>
</table>

PSNR (dB) on the held-out views, of the 2DGS model before BEA-GS → after BEA-GS. **LLFF** is measured on the original images, **LLFF undist.** on the warped ones.

| | Mip-NeRF 360 | LeRF | LLFF | LLFF undist. | 3DOVS |
|---|---|---|---|---|---|
| This code | 28.57 → 28.55 | 24.70 → 24.63 | 22.86 → 22.87 | 23.10 → 23.10 | 26.02 → 25.92 |

[docs/results.md](docs/results.md) has the scores per scene, the scores before BEA-GS (2DGS with labels voted from the input masks), and the four 2DGS trainings of `room`.

## Changes to the setup of the paper

The base 2DGS training differs from the paper in three points, and the LLFF data in one.

**Base 2DGS training**

1. **Opacity decay instead of opacity reset.** Public 2DGS resets the opacity of all Gaussians to 0.01 every 3,000 iterations while it densifies. Here, after every optimizer step until iteration 15,000, the opacity of every Gaussian that received an opacity gradient is multiplied by 0.999 (`--opacity_decay 0.999`, [beags/opacity.py](beags/opacity.py)). Gaussians with opacity below 0.05 are removed every 100 iterations, as in 2DGS. In a pilot on four scenes, with training images held out for validation, the decay raised the PSNR by 0.17 dB. Some trainings of `room` broke with both the decay and the opacity reset (see point 3).
2. **Signed densification gradients.** Densification uses the signed position gradients of public 2DGS; the last version of our code for the paper used absolute gradients. We compared both by the test PSNR on Mip-NeRF 360, with one run per scene and the opacity reset of 2DGS: absolute gradients broke the 2DGS training of `kitchen` and `room`. `--absolute_densification` in `scripts/reproduce.py` switches to absolute gradients, though not exactly as our code for the paper computed them.
3. **Four 2DGS runs for `room`.** The 2DGS training of `room` (Mip-NeRF 360) is unstable: in some runs the depth distortion loss suddenly jumps and the scene fills with floaters (test PSNR 8 to 10 dB lower). This happens before BEA-GS starts, and the unmodified public 2DGS code does the same in 2 of 4 runs. With floaters in the scene, the scores of `room` measure where the floaters fall rather than the segmentation. We therefore trained `room` four times and kept the run with the lowest peak of the distortion loss during training, a rule that uses no test image and was fixed before the runs. Two of the four runs broke; all four are in [docs/results.md](docs/results.md#room-four-base-trainings).

**LLFF data**

4. **LLFF without lens distortion.** The LLFF ground truth was drawn on undistorted images: in all seven scenes, its size is that of the undistorted images made by COLMAP. The LLFF images have lens distortion, which 2DGS ignores. [scripts/undistort_scene.py](scripts/undistort_scene.py) warps the images (bicubic, JPEG quality 98) and the input masks (bilinear, threshold 0.5) to a pinhole camera with the same poses and focal length; the image size follows COLMAP's rule for undistorted images without empty borders. The images and the held-out views stay the same; only their pixels are warped. Training, evaluation and PSNR of the **LLFF undist.** column use the warped images. In the **LLFF** column, which uses the original images as in the paper, the ground truth is stretched to their size.

## Evaluation protocol

Two families of metrics are computed for every object in every image that has ground truth of the whole object (`gt_masks_extracted`):

- **Rendered:** the object's share of the pixel weight in the full scene, at a threshold of 0.5, against the visible object pixels.
- **Extracted:** the object's Gaussians rendered alone, at an opacity threshold of 0.1, against the whole object.

Scores are averaged over all image and object pairs of a scene, then over scenes. If an object is absent from the ground truth of an image, its IoU and BIoU are 1 when nothing is predicted and 0 otherwise. Boundary IoU uses a band of 2 % of the image diagonal. This is the protocol of the paper.

- **Held-out views:** every 8th image and every image whose name starts with `test`; for 3DOVS, the images with ground truth.
- **LLFF:** the ground truth belongs to a training image in `fern`, `orchids` and `trex`, and to a held-out image in the other four scenes.
- **3DOVS:** the input masks do not list the objects in the same order as the ground truth. We matched them by hand; the matches are in [configs/id_maps.json](configs/id_maps.json).

## Implementation details

Details that the paper does not spell out:

- **Voxel size:** the point density is measured with the 25 nearest neighbours, and the voxel side is set so that a voxel holds 2,000 points at that density (`k = 2000`).
- **Occupancy loss:** applies to the Gaussians of objects, not of the background, and acts on position, size, orientation and opacity.
- **Boundary loss:** Gaussians with the correct label take part in the compositing but get no gradient from this loss.
- **Pixel labels:** a pixel takes the object channel with the highest score if that score is above 0.5, and background otherwise.

## Repository

Our code is in `beags/`, `prepare.py`, `finetune.py`, `evaluate.py`, `scripts/{reproduce,aggregate,check_masks,stage_scene,undistort_scene}.py`, `configs/` and `tests/`. The rest is 2DGS at commit `7698ad7` with small changes for labels, data splits and cameras; its documentation is in [docs/README_2DGS.md](docs/README_2DGS.md).

## License

This code is a derivative of Gaussian Splatting and 2D Gaussian Splatting and is released under the same [license](LICENSE.md), which allows **non-commercial research and evaluation use only**.

## Citation

```bibtex
@inproceedings{Mazzucchelli2026BEAGS,
  title     = {{BEA-GS}: {BEyond RAdiance} Supervision in {3DGS} for Precise Object Extraction},
  author    = {Mazzucchelli, Alessio and Naranjo-Almeida, Maria and Bustos-Sanchez, Jorge and Dimiccoli, Mariella and Moreno-Noguer, Francesc and Sanchez-Riera, Jordi and Penate-Sanchez, Adrian},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
@inproceedings{Huang2DGS2024,
  title     = {2D Gaussian Splatting for Geometrically Accurate Radiance Fields},
  author    = {Huang, Binbin and Yu, Zehao and Chen, Anpei and Geiger, Andreas and Gao, Shenghua},
  booktitle = {SIGGRAPH 2024 Conference Papers},
  publisher = {Association for Computing Machinery},
  year      = {2024},
  doi       = {10.1145/3641519.3657428}
}
```
