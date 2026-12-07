# BEA-GS: BEyond RAdiance Supervision in 3DGS for Precise Object Extraction

CVPR 2026 | [Paper (arXiv 2605.09662)](https://arxiv.org/abs/2605.09662)

BEA-GS takes a trained [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) scene and object masks for its training images. It gives every Gaussian one object label and refines the Gaussians for 3,000 iterations, so that an object can be cut out of the scene by selecting the Gaussians with its label.

This repository is a reimplementation, written from the paper and a behavioural description of the original code, on top of the public 2DGS code. It is not the code that produced the numbers in the paper. [What differs from the paper](#differences-from-the-paper-and-from-the-original-runs) is listed below.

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

The loader writes `sparse/0/points3D.ply` into the scene. If your data is read-only, `scripts/stage_scene.py` creates a writable view of a scene with linked images. The 3DOVS scene `table` needs it in any case, because two of its images have other names on disk than in the COLMAP model; the docstring of the script shows the command.

## Run one scene

```bash
OUT=output/garden
python train.py -s $DATA_ROOT/mipnerf360/garden -i images_4 -m $OUT/base --eval --lambda_dist 100 --lambda_normal 0.05
python prepare.py  --base_path $OUT/base --masks $MASK_ROOT/mipnerf360/sam2/garden --prep_path $OUT/prep
python finetune.py --base_path $OUT/base --prep_path $OUT/prep --output $OUT/finetuned
python evaluate.py --base_path $OUT/base --model $OUT/finetuned --output $OUT/metrics.json \
    --gt_masks $MASK_ROOT/mipnerf360/gt_masks/garden --gt_masks_extracted $MASK_ROOT/mipnerf360/gt_masks_extracted/garden
```

Pass the two `--lambda` values explicitly: the 2DGS default for the distortion loss is 0.

The result is `finetuned/point_cloud/iteration_3000/point_cloud.ply` plus `finetuned/gaussian_labels.npy`, one label per Gaussian in the same order. To extract object `k`, keep the Gaussians with label `k`. `prepare.py` also writes previews of the masks before and after reprojection to `prep/previews/`.

## Reproduce the benchmark

```bash
# one scene: Table 1 or 2 and all rows of Table 3
python scripts/reproduce.py --dataset mipnerf360 --scene garden --data_root $DATA_ROOT --mask_root $MASK_ROOT \
    --output_root $OUTPUT_ROOT --variants baseline full no_occ no_bound no_reprojection
# table over all finished scenes, next to the paper values
python scripts/aggregate.py --output_root $OUTPUT_ROOT --variants baseline full no_occ no_bound no_reprojection --per_scene
```

Finished stages are skipped, so an interrupted run can be started again. If a finished stage was made with other settings, the script stops. Parallel runs on one machine need different `--port` values.

## Evaluation protocol

Two families of metrics are computed for every object in every image with ground truth:

- **Rendered:** the object's share of the pixel weight in the full scene, at a threshold of 0.5, against the visible object pixels.
- **Extracted:** the object's Gaussians rendered alone, at an opacity threshold of 0.1, against the whole object.

Scores are averaged over all image and object pairs of a scene, then over scenes. Boundary IoU uses a band of 2 % of the image diagonal.

The original metric script is lost. We therefore print two rules for averaging:

| | `paper` | `strict` |
|---|---|---|
| Object absent from the ground truth | scores 1 if nothing is predicted, else 0 | pair is skipped |
| Images used for the rendered metrics | only those that also have extracted ground truth | all with ground truth |

We compare with the paper under the rule `paper`. It is the best-documented protocol, not a proven one, and we had seen results of an earlier port of the method when we chose it. It was fixed before the first result of this code.

- **Held-out views:** every 8th image and every image whose name starts with `test`; for 3DOVS, the images with ground truth. They are never used for training.
- **LLFF:** the ground truth belongs to a training image in `fern`, `orchids` and `trex`, and to a held-out image in the other four scenes.
- **3DOVS:** the object ids of the ground truth are a permutation of those of the input masks. [configs/id_maps.json](configs/id_maps.json) maps them. The maps come from the overlap between input masks and ground truth, never from predictions.

## Differences from the paper and from the original runs

Details that the paper leaves open or words differently:

- **Voxel size:** the density is measured with the 25 nearest neighbours, and the voxel side is chosen so that a voxel holds 2,000 points at that density. `k = 2000` is the target count, not the number of neighbours.
- **Occupancy loss:** it covers the Gaussians of objects, not the background. It moves position, size and orientation as well as opacity.
- **Boundary loss:** the gradient is one-sided. Gaussians with the right label take part in the compositing but get no gradient from this loss.
- **Pixel labels:** a pixel gets the best object channel if its score is above 0.5, and background otherwise.

Known differences from the original runs:

- The original base training could also draw held-out views in its first half. This code never does.
- The last version of the original code densified the base on absolute position gradients. Here the base uses the signed gradients of public 2DGS. With absolute gradients and the distortion loss, our base training diverged in two of seven Mip-NeRF 360 scenes. `--absolute_densification` in `scripts/reproduce.py` turns them on.
- All scenes use the same settings. The original runs probably switched the distortion and normal losses off for `fern`, and stopped densification early for `lawn`.
- The point cloud is rendered from training views only.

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
