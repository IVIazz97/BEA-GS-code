# BEA-GS: BEyond RAdiance Supervision in 3DGS for Precise Object Extraction

CVPR 2026 | [Paper (arXiv 2605.09662)](https://arxiv.org/abs/2605.09662)

BEA-GS takes a trained [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) scene and object masks for its training images. It gives every Gaussian one object label and refines the Gaussians for 3,000 iterations, so that an object can be cut out of the scene by selecting the Gaussians with its label.

This repository is our reimplementation of BEA-GS on top of the public 2DGS code. It is not the code that produced the numbers in the paper. The BEA-GS stage follows the paper; the base 2DGS model and the LLFF data are set up differently, as [listed below](#changes-to-the-setup-of-the-paper).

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

The rasterizer in `submodules/` is a modified copy of [diff-surfel-rasterization](https://github.com/hbb1/diff-surfel-rasterization) (commit `7bdbd51`). The public version does not work here, because it has no boundary channel.

## Data

```
<data_root>/<dataset>/<scene>/         COLMAP scene: images/ (or images_4/) and sparse/0/
<mask_root>/<dataset>/sam2/<scene>/                 input masks, one per training image
<mask_root>/<dataset>/gt_masks/<scene>/             ground truth of the visible object pixels
<mask_root>/<dataset>/gt_masks_extracted/<scene>/   ground truth of the whole object, without occluders
```

A mask file is `<image name without extension>.npy` with shape `(C, H, W)` and values 0 or 1. Channel 0 is the background and channel `k` is object `k`. An object must keep the same channel in all images. Masks are resized to the training resolution. The dataset names and scene lists are in [configs/datasets.json](configs/datasets.json).

Download the scenes of Mip-NeRF 360, LeRF, LLFF and 3DOVS from their authors. The input masks (made with SAM2) and the ground truth of the benchmark are in [masks_datasets.zip](https://drive.google.com/file/d/1OUYWViKhz6WwoV9lcTbOwNP-SKTcWzdo/view?usp=sharing) (3.2 GB), also linked from the [project page](https://iviazz97.github.io/bea-gs/). All results in this repository use these masks. This repository has no script to create masks; you can run the method on your own masks in the format above.

### LLFF without lens distortion

The results below use LLFF without lens distortion. The COLMAP models of LLFF have SIMPLE_RADIAL cameras, while 2DGS renders with a pinhole camera. This script resamples the images and the input masks of one scene to a pinhole camera:

```bash
python scripts/undistort_scene.py --source $DATA_ROOT/llff/fern --output $DATA_ROOT_UND/llff/fern \
    --masks $MASK_ROOT/llff/sam2/fern --masks_output $MASK_ROOT_UND/llff/sam2/fern \
    --only_resize $(ls $MASK_ROOT/llff/gt_masks/fern | sed 's/.npy$//')
```

Link or copy the ground truth (`gt_masks`, `gt_masks_extracted`) unchanged into the new mask root: it was drawn on undistorted images already. `--only_resize` names the image with ground truth, whose input mask is in the undistorted frame as well (see [the changes](#changes-to-the-setup-of-the-paper)). Use the new folders as `$DATA_ROOT` and `$MASK_ROOT` for LLFF.

### Writable scenes

The loader writes `sparse/0/points3D.ply` into the scene. If your data is read-only, `scripts/stage_scene.py` creates a writable view of a scene with linked images. The 3DOVS scene `table` needs it in any case, because two of its images have other names on disk than in the COLMAP model; the docstring of the script shows the command.

## Run one scene

```bash
OUT=output/garden
python train.py -s $DATA_ROOT/mipnerf360/garden -i images_4 -m $OUT/base --eval --lambda_dist 100 --lambda_normal 0.05 --opacity_decay 0.999
python prepare.py  --base_path $OUT/base --masks $MASK_ROOT/mipnerf360/sam2/garden --prep_path $OUT/prep
python finetune.py --base_path $OUT/base --prep_path $OUT/prep --output $OUT/finetuned
python evaluate.py --base_path $OUT/base --model $OUT/finetuned --output $OUT/metrics.json \
    --gt_masks $MASK_ROOT/mipnerf360/gt_masks/garden --gt_masks_extracted $MASK_ROOT/mipnerf360/gt_masks_extracted/garden
```

Pass the two `--lambda` values explicitly: the 2DGS default for the distortion loss is 0. `--opacity_decay 0.999` replaces the opacity reset of 2DGS (see [the changes](#changes-to-the-setup-of-the-paper)); without it you get the base training of public 2DGS.

For 3DOVS use `scripts/reproduce.py` (next section). It also passes the list of held-out images (`--test_list` of `train.py`) and the object id map (`--id_map` of `evaluate.py`). Without them, images with ground truth are used for training and objects are compared with the wrong ids.

The result is `finetuned/point_cloud/iteration_3000/point_cloud.ply` plus `finetuned/gaussian_labels.npy`, one label per Gaussian in the same order. To extract object `k`, keep the Gaussians with label `k`. `prepare.py` also writes previews of the masks before and after reprojection to `prep/previews/`.

## Reproduce the benchmark

```bash
# one scene: the base with labels (baseline) and the full method
python scripts/reproduce.py --dataset mipnerf360 --scene garden --data_root $DATA_ROOT --mask_root $MASK_ROOT \
    --output_root $OUTPUT_ROOT --variants baseline full --opacity_decay 0.999
# table over all finished scenes, next to the paper values
python scripts/aggregate.py --output_root $OUTPUT_ROOT --variants baseline full --per_scene
```

The ablation rows of Table 3 are the variants `no_occ`, `no_bound` and `no_reprojection`. Finished stages are skipped, so an interrupted run can be started again. If a finished stage was made with other settings, the script stops, so every configuration needs its own output root. Parallel runs on one machine need different `--port` values.

## Results

Full method, Acc / IoU / BIoU in percent, mean over the scenes of a dataset. One run per scene (seed 0; `room`: seed 1, see below), [evaluation protocol](#evaluation-protocol) of the paper. These numbers come from the [setup described below](#changes-to-the-setup-of-the-paper), which differs from the paper in the base 2DGS model and in the LLFF data. The BEA-GS stage is unchanged from the paper.

| Dataset | Extracted, paper | Extracted, this code | Rendered, paper | Rendered, this code | PSNR before → after BEA-GS, paper | PSNR before → after BEA-GS, this code |
|---|---|---|---|---|---|---|
| Mip-NeRF 360 | 99.1 / 92.0 / 85.8 | 99.1 / 92.0 / 85.6 | 99.2 / 89.8 / 85.3 | 99.2 / 91.9 / 86.0 | 29.1 → 29.1 | 28.57 → 28.55 |
| LeRF | 99.2 / 89.4 / 83.6 | 99.2 / 89.4 / 83.8 | 99.8 / 92.0 / 88.5 | 99.8 / 91.8 / 88.6 | 25.2 → 25.0 | 24.70 → 24.63 |
| LLFF | 98.6 / 93.0 / 80.7 | 99.0 / 95.0 / 83.6 | 98.5 / 92.4 / 82.9 | 99.0 / 95.1 / 85.7 | 25.0 → 24.9 | 23.10 → 23.10 |
| 3DOVS | 99.7 / 93.2 / 87.3 | 99.8 / 94.4 / 89.0 | 99.8 / 93.7 / 87.8 | 99.8 / 94.6 / 89.1 | 26.7 → 26.5 | 26.02 → 25.92 |

- **Mip-NeRF 360 and LeRF** match the paper: no score is more than 0.2 points lower, and the rendered IoU and BIoU of Mip-NeRF 360 are 2.1 and 0.7 points higher. **LLFF** is above the paper by 2.0 IoU and 2.9 BIoU points (extracted) and by 2.7 and 2.8 (rendered), **3DOVS** by 1.2 and 1.7 (extracted) and by 0.9 and 1.3 (rendered).
- **Most of the LLFF gain comes from removing the lens distortion**, which aligns the ground truth with the images. With lens distortion, the same setup scores 98.6 / 93.0 / 79.3 (extracted) and 98.5 / 92.3 / 80.8 (rendered).
- **PSNR** is 0.4 to 1.8 dB below the paper after BEA-GS. BEA-GS itself lowers the mean PSNR of a dataset by at most 0.1 dB (paper: up to 0.2 dB). The LLFF PSNR is measured on the resampled test images, not on the original ones, so it is not directly comparable with the paper.
- **`room`** (Mip-NeRF 360) uses the base of seed 1, because the 2DGS training of this scene breaks with some seeds; see [below](#changes-to-the-setup-of-the-paper). With a broken base (seed 3), the Mip-NeRF 360 mean drops to 99.1 / 90.6 / 84.2 (extracted); with the other broken one (seed 0) it stays at 99.1 / 92.0 / 85.6. The PSNR drops to 27.2 and 27.4 dB.

[docs/results.md](docs/results.md) has the scores per scene, the base with labels before BEA-GS, all four trainings of `room` and the LLFF run with lens distortion. Results of the [earlier setup](docs/earlier_setup/results.md), with the base training of public 2DGS and the original LLFF images, include the ablation of Table 3 and a second seed.

## Changes to the setup of the paper

The method of the paper, the BEA-GS stage of 3,000 iterations, is unchanged. Three things around it differ:

1. **Base model: opacity decay instead of opacity reset.** Public 2DGS caps the opacity of all Gaussians at 0.01 every 3,000 iterations while it densifies. This code never resets the opacity. Instead, after every optimizer step until iteration 15,000 (the end of densification), it multiplies the opacity of every Gaussian that received an opacity gradient in that step by 0.999 (`--opacity_decay 0.999`, [beags/opacity.py](beags/opacity.py)). Gaussians whose opacity falls below 0.05 are removed every 100 iterations, as in 2DGS. In a pilot on training images held out for validation, the decay changed the PSNR by +0.17 dB on four scenes, but broke `room` in 2 of 4 runs instead of 1 of 4.
2. **`room`: a base trained with another seed.** The 2DGS training of `room` is unstable: in some runs the depth distortion loss jumps, and the base model ends up with floaters and artefacts across the scene (its test PSNR is 8 to 10 dB lower). This is a problem of 2DGS, not of BEA-GS: it happens before BEA-GS runs, and the unmodified public 2DGS code breaks on `room` as well, in 2 of 4 runs ([earlier setup](docs/earlier_setup/results.md#stability-of-the-base-model-on-room-mip-nerf-360)). On a broken base, the scores of `room` depend on where the floaters fall rather than on the segmentation: the full method loses about 10 IoU points with one broken base (seed 3) and almost nothing with the other (seed 0). We therefore trained the base of `room` with seeds 0 to 3 and used a run without this failure: seed 1, the run with the lowest maximum of the distortion loss during training. This criterion uses no test image and was fixed before the runs. Seeds 0 and 3 broke. All four runs are in [docs/results.md](docs/results.md#room-four-base-trainings). The other 26 scenes use seed 0.
3. **LLFF without lens distortion.** The LLFF ground truth was drawn on undistorted images: in all seven scenes its size is that of the undistorted images that COLMAP makes. The training images have lens distortion, and 2DGS ignores it. [scripts/undistort_scene.py](scripts/undistort_scene.py) resamples images and input masks to a pinhole camera with the same poses and focal length; the image size follows COLMAP's rule for undistorted images without empty borders. Images are resampled bicubically and stored as JPEG at quality 98, masks bilinearly with a threshold of 0.5. The input mask of the image with ground truth (one per scene) was already in the undistorted frame, so it is only resized. Effects:
   - The ground truth now lines up with the images and the renders. In the earlier setup, stretching it onto the distorted images cost about 2.6 IoU and 4.7 BIoU points (rendered).
   - The test images are resampled, so PSNR is measured on other pixels than in the paper.

## Evaluation protocol

Two families of metrics are computed for every object in every image that has extracted ground truth:

- **Rendered:** the object's share of the pixel weight in the full scene, at a threshold of 0.5, against the visible object pixels.
- **Extracted:** the object's Gaussians rendered alone, at an opacity threshold of 0.1, against the whole object.

Scores are averaged over all image and object pairs of a scene, then over scenes. If an object is absent from the ground truth of an image, its IoU and BIoU are 1 when nothing is predicted and 0 otherwise; Acc is the pixel accuracy as usual. Boundary IoU uses a band of 2 % of the image diagonal. This is the protocol of the paper.

- **Held-out views:** every 8th image and every image whose name starts with `test`; for 3DOVS, the images with ground truth. They are never used for training.
- **LLFF:** the ground truth belongs to a training image in `fern`, `orchids` and `trex`, and to a held-out image in the other four scenes. It was drawn on undistorted images. With the [undistorted data](#llff-without-lens-distortion) it has the size of the images. On the original images it is stretched to the image size, as in our original code, which leaves a shift.
- **3DOVS:** the object ids of the ground truth are a permutation of those of the input masks. [configs/id_maps.json](configs/id_maps.json) maps them. The maps come from the overlap between input masks and ground truth, never from predictions.

## Implementation details

Details of the method that the paper does not spell out:

- **Voxel size:** we measure the point density with the 25 nearest neighbours and choose the voxel side so that a voxel holds 2,000 points at that density. `k = 2000` is this target count, not a number of neighbours.
- **Occupancy loss:** it applies to the Gaussians of objects only, not to the background, and acts on position, size and orientation as well as opacity.
- **Boundary loss:** the gradient is one-sided. Gaussians with the correct label take part in the compositing but get no gradient from this loss.
- **Pixel labels:** a pixel takes the object channel with the highest score if that score is above 0.5, and background otherwise.

## Other differences from our original runs

Besides the [changes above](#changes-to-the-setup-of-the-paper):

- **Densification gradients.** The last version of our original code densified the base on absolute position gradients; this code uses the signed gradients of public 2DGS. We chose signed gradients after comparing the test PSNR of both on Mip-NeRF 360 with one seed, where absolute gradients failed on `kitchen` and `room`. In later runs, absolute gradients were also clearly worse on `figurines`, `teatime` and `covered_desk`, but reached a higher PSNR on LLFF (23.8 against 22.5 dB), and signed gradients can fail on `room` too. `--absolute_densification` in `scripts/reproduce.py` switches to absolute gradients; it does not replicate our original implementation exactly.
- **Same settings for every scene.** Our runs for the paper probably trained `fern` without the distortion and normal losses and stopped densification early on `lawn`; the [earlier setup](docs/earlier_setup/results.md#scene-specific-settings-seed-0) shows both.

## Repository

Our code is in `beags/`, `prepare.py`, `finetune.py`, `evaluate.py`, `scripts/{reproduce,aggregate,check_masks,stage_scene}.py`, `configs/` and `tests/`. The rest is 2DGS at commit `7698ad7` with small changes for labels, data splits and cameras. Its original documentation is in [docs/README_2DGS.md](docs/README_2DGS.md).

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
