# Results

Generated with `scripts/aggregate.py`. Acc / IoU / BIoU in percent. The README explains the [evaluation protocol](../README.md#evaluation-protocol) and the [changes to the setup of the paper](../README.md#changes-to-the-setup-of-the-paper).

All runs: seed 0, one run per scene, opacity decay 0.999 instead of the opacity reset in the 2DGS training. `baseline` is 2DGS with labels voted from the input masks, before BEA-GS; `full` is BEA-GS. The tables under [All datasets](#all-datasets-llff-without-lens-distortion) use LLFF without lens distortion (**LLFF undist.** in the README); [LLFF with lens distortion](#llff-with-lens-distortion) has the original images (**LLFF** in the README). The 2DGS training of `room` (Mip-NeRF 360) is unstable, so its run is the one with seed 1, one of four runs, chosen as described [below](#room-four-base-trainings).

Commands, with `$OUT` as output root, and `$DATA_ROOT` and `$MASK_ROOT` holding LLFF without lens distortion (see the [README](../README.md#llff-without-lens-distortion)):

```bash
# every scene
python scripts/reproduce.py --dataset <dataset> --scene <scene> --data_root $DATA_ROOT --mask_root $MASK_ROOT --output_root $OUT \
    --variants baseline full --opacity_decay 0.999 --seed 0
# room (Mip-NeRF 360): seeds 0 to 3, each in its own root; keep the one with the lowest maximum of
# train_loss_patches/dist_loss in TensorBoard (seed 1 here)
python scripts/reproduce.py --dataset mipnerf360 --scene room --data_root $DATA_ROOT --mask_root $MASK_ROOT --output_root $OUT_ROOM/seed<s> \
    --variants baseline full --opacity_decay 0.999 --seed <s>
python scripts/aggregate.py --output_root $OUT --per_scene --variants baseline full --replace mipnerf360/room=$OUT_ROOM/seed1
# LLFF with lens distortion: the first command for LLFF, with the original $DATA_ROOT and $MASK_ROOT and another output root
```

The tables name commit `11301bf`, which is not in the public history; its code is part of `9d15551`. With these commands, `9d15551` and every later commit compute the same as `11301bf`.

## All datasets (LLFF without lens distortion)
### baseline

Seed 0, signed densification gradients, opacity decay 0.999 instead of resets. Commits: base 11301bf, prepare 11301bf, evaluate 11301bf. **Mip-NeRF 360 / room:** the run with seed 1, see [below](#room-four-base-trainings).

| Dataset | Scene | Extracted | Rendered | PSNR | Gaussians |
|---|---|---|---|---|---|
| Mip-NeRF 360 | bicycle | 94.2 / 57.4 / 58.1 | 97.3 / 72.0 / 73.2 | 24.73 | 6,118,725 |
| Mip-NeRF 360 | bonsai | 99.5 / 92.3 / 86.0 | 99.7 / 95.1 / 91.5 | 31.87 | 871,908 |
| Mip-NeRF 360 | counter | 97.9 / 76.5 / 55.1 | 99.9 / 97.7 / 94.5 | 28.60 | 726,130 |
| Mip-NeRF 360 | garden | 99.3 / 95.7 / 91.2 | 99.8 / 98.3 / 96.3 | 26.68 | 3,227,508 |
| Mip-NeRF 360 | kitchen | 98.5 / 90.2 / 68.8 | 99.6 / 97.4 / 90.1 | 30.69 | 798,582 |
| Mip-NeRF 360 | room | 99.7 / 92.5 / 87.6 | 100.0 / 98.4 / 95.6 | 31.36 | 1,319,888 |
| Mip-NeRF 360 | stump | 97.5 / 85.2 / 57.2 | 97.7 / 83.7 / 65.0 | 26.06 | 3,590,419 |
| **Mip-NeRF 360** | **mean of 7/7** | **98.1 / 84.2 / 72.0** | **99.1 / 91.8 / 86.6** | **28.57** | |
| Mip-NeRF 360 | paper | 98.1 / 83.9 / 72.8 | - | 29.1 | |
| LeRF | figurines | 99.6 / 76.6 / 73.0 | 99.9 / 93.0 / 91.3 | 23.98 | 1,674,183 |
| LeRF | ramen | 97.4 / 71.6 / 49.7 | 99.5 / 88.1 / 78.8 | 25.71 | 447,966 |
| LeRF | teatime | 99.2 / 68.7 / 64.4 | 99.8 / 78.8 / 77.0 | 24.41 | 1,978,415 |
| **LeRF** | **mean of 3/3** | **98.7 / 72.3 / 62.4** | **99.8 / 86.6 / 82.4** | **24.70** | |
| LeRF | paper | 98.3 / 66.3 / 56.6 | - | 25.2 | |
| LLFF | fern | 93.8 / 82.2 / 34.4 | 95.9 / 87.0 / 68.7 | 23.27 | 686,958 |
| LLFF | flower | 99.0 / 95.8 / 78.1 | 99.5 / 97.7 / 88.3 | 26.45 | 469,199 |
| LLFF | fortress | 97.1 / 86.7 / 56.2 | 99.8 / 98.9 / 91.5 | 28.72 | 475,228 |
| LLFF | horns | 99.5 / 94.2 / 74.5 | 99.7 / 97.3 / 86.3 | 24.89 | 517,971 |
| LLFF | leaves | 99.7 / 95.1 / 86.3 | 99.8 / 96.9 / 90.3 | 16.56 | 1,645,553 |
| LLFF | orchids | 99.1 / 94.5 / 88.6 | 99.7 / 98.1 / 94.0 | 19.00 | 1,018,858 |
| LLFF | trex | 96.1 / 75.6 / 69.4 | 99.0 / 91.9 / 90.6 | 22.83 | 381,374 |
| **LLFF** | **mean of 7/7** | **97.8 / 89.2 / 69.7** | **99.1 / 95.4 / 87.1** | **23.10** | |
| LLFF | paper | 97.2 / 86.8 / 66.4 | - | 25.0 | |
| 3DOVS | bed | 99.4 / 89.1 / 79.9 | 99.9 / 97.0 / 92.1 | 25.34 | 537,507 |
| 3DOVS | bench | 99.7 / 91.7 / 85.1 | 99.9 / 95.0 / 91.9 | 26.29 | 1,205,259 |
| 3DOVS | blue_sofa | 99.3 / 78.1 / 69.2 | 99.7 / 94.3 / 88.9 | 24.25 | 1,459,389 |
| 3DOVS | covered_desk | 99.2 / 86.5 / 74.0 | 99.8 / 95.3 / 89.8 | 26.13 | 141,125 |
| 3DOVS | lawn | 99.8 / 93.5 / 88.1 | 99.9 / 96.2 / 93.3 | 18.84 | 1,771,939 |
| 3DOVS | office_desk | 99.3 / 90.3 / 76.0 | 99.9 / 97.8 / 94.0 | 29.64 | 513,721 |
| 3DOVS | room | 97.9 / 76.7 / 65.3 | 99.8 / 95.1 / 92.1 | 27.31 | 253,560 |
| 3DOVS | snacks | 99.4 / 88.1 / 77.9 | 99.7 / 93.8 / 85.6 | 29.81 | 282,118 |
| 3DOVS | sofa | 99.2 / 84.9 / 74.4 | 99.8 / 94.8 / 90.2 | 25.43 | 314,209 |
| 3DOVS | table | 98.2 / 79.5 / 65.3 | 99.7 / 93.1 / 88.4 | 27.17 | 165,353 |
| **3DOVS** | **mean of 10/10** | **99.1 / 85.8 / 75.5** | **99.8 / 95.2 / 90.6** | **26.02** | |
| 3DOVS | paper | 98.3 / 76.8 / 65.6 | - | 26.7 | |

### full

Seed 0, signed densification gradients, opacity decay 0.999 instead of resets. Commits: base 11301bf, prepare 11301bf, finetune 11301bf, evaluate 11301bf. **Mip-NeRF 360 / room:** the run with seed 1, see [below](#room-four-base-trainings).

| Dataset | Scene | Extracted | Rendered | PSNR | Gaussians |
|---|---|---|---|---|---|
| Mip-NeRF 360 | bicycle | 97.6 / 75.9 / 77.5 | 97.7 / 74.4 / 74.6 | 24.67 | 4,783,825 |
| Mip-NeRF 360 | bonsai | 99.6 / 94.3 / 90.1 | 99.7 / 94.8 / 91.2 | 31.78 | 731,719 |
| Mip-NeRF 360 | counter | 99.8 / 97.2 / 91.6 | 99.9 / 97.8 / 94.0 | 28.67 | 599,222 |
| Mip-NeRF 360 | garden | 99.7 / 98.2 / 96.0 | 99.7 / 98.1 / 95.8 | 26.72 | 2,724,926 |
| Mip-NeRF 360 | kitchen | 99.6 / 96.8 / 88.4 | 99.7 / 97.5 / 90.5 | 30.66 | 665,712 |
| Mip-NeRF 360 | room | 99.9 / 97.3 / 95.8 | 100.0 / 98.3 / 95.7 | 31.34 | 1,033,820 |
| Mip-NeRF 360 | stump | 97.7 / 84.5 / 60.0 | 97.6 / 82.6 / 59.9 | 25.98 | 3,083,655 |
| **Mip-NeRF 360** | **mean of 7/7** | **99.1 / 92.0 / 85.6** | **99.2 / 91.9 / 86.0** | **28.55** | |
| Mip-NeRF 360 | paper | 99.1 / 92.0 / 85.8 | 99.2 / 89.8 / 85.3 | 29.1 | |
| LeRF | figurines | 99.9 / 93.1 / 91.4 | 99.9 / 93.4 / 92.1 | 24.01 | 1,242,673 |
| LeRF | ramen | 97.9 / 86.8 / 74.3 | 99.6 / 89.4 / 82.5 | 25.60 | 374,975 |
| LeRF | teatime | 99.7 / 88.3 / 85.6 | 99.9 / 92.4 / 91.3 | 24.27 | 1,572,472 |
| **LeRF** | **mean of 3/3** | **99.2 / 89.4 / 83.8** | **99.8 / 91.8 / 88.6** | **24.63** | |
| LeRF | paper | 99.2 / 89.4 / 83.6 | 99.8 / 92.0 / 88.5 | 25.0 | |
| LLFF | fern | 95.9 / 87.3 / 43.0 | 96.0 / 87.3 / 71.8 | 23.27 | 593,221 |
| LLFF | flower | 99.5 / 97.9 / 89.9 | 99.4 / 97.2 / 81.9 | 26.40 | 397,704 |
| LLFF | fortress | 99.8 / 99.0 / 93.2 | 99.7 / 98.4 / 86.7 | 28.72 | 423,958 |
| LLFF | horns | 99.7 / 97.1 / 88.4 | 99.7 / 97.1 / 87.1 | 24.87 | 421,683 |
| LLFF | leaves | 99.8 / 96.7 / 90.1 | 99.8 / 96.6 / 89.5 | 16.63 | 1,217,353 |
| LLFF | orchids | 99.3 / 96.1 / 91.9 | 99.7 / 98.0 / 93.0 | 18.94 | 898,942 |
| LLFF | trex | 98.8 / 91.0 / 88.5 | 98.9 / 91.3 / 89.7 | 22.87 | 305,989 |
| **LLFF** | **mean of 7/7** | **99.0 / 95.0 / 83.6** | **99.0 / 95.1 / 85.7** | **23.10** | |
| LLFF | paper | 98.6 / 93.0 / 80.7 | 98.5 / 92.4 / 82.9 | 24.9 | |
| 3DOVS | bed | 99.9 / 96.8 / 92.1 | 99.8 / 96.3 / 88.9 | 25.23 | 456,140 |
| 3DOVS | bench | 99.9 / 95.3 / 92.1 | 99.9 / 94.4 / 91.1 | 26.24 | 1,101,777 |
| 3DOVS | blue_sofa | 99.9 / 94.6 / 89.0 | 99.7 / 94.0 / 88.0 | 24.07 | 854,041 |
| 3DOVS | covered_desk | 99.8 / 95.9 / 90.1 | 99.8 / 94.8 / 89.0 | 26.07 | 125,608 |
| 3DOVS | lawn | 99.9 / 96.7 / 91.9 | 99.8 / 95.4 / 92.1 | 18.86 | 1,602,633 |
| 3DOVS | office_desk | 99.5 / 94.5 / 86.2 | 99.9 / 97.7 / 93.6 | 29.39 | 468,901 |
| 3DOVS | room | 99.7 / 90.9 / 86.1 | 99.8 / 94.4 / 90.1 | 27.12 | 235,490 |
| 3DOVS | snacks | 99.8 / 94.6 / 86.7 | 99.7 / 92.4 / 82.5 | 29.70 | 265,033 |
| 3DOVS | sofa | 99.8 / 95.6 / 91.7 | 99.8 / 94.2 / 88.8 | 25.46 | 270,734 |
| 3DOVS | table | 99.5 / 88.6 / 83.9 | 99.7 / 92.5 / 87.0 | 27.11 | 147,931 |
| **3DOVS** | **mean of 10/10** | **99.8 / 94.4 / 89.0** | **99.8 / 94.6 / 89.1** | **25.92** | |
| 3DOVS | paper | 99.7 / 93.2 / 87.3 | 99.8 / 93.7 / 87.8 | 26.5 | |

## `room`: four base trainings

The 2DGS training of `room` (Mip-NeRF 360) is unstable: in some runs the depth distortion loss jumps, and the base ends up with floaters and artefacts across the scene (test PSNR 8 to 10 dB lower). This happens before BEA-GS runs, and the unmodified public 2DGS code shows it too: run four times with the same settings (`lambda_dist = 100`, `lambda_normal = 0.05`), its base reached a test PSNR of 31.43, 22.16, 22.43 and 31.27 dB. Its runs differ because the GPU code is not deterministic. On such a base, the scores of `room` depend on where the floaters fall rather than on the segmentation: compare the broken seeds 0 and 3 below. We therefore trained `room` with seeds 0 to 3 and used the run with the lowest maximum of the distortion loss during training (`distort` in the progress bar, `train_loss_patches/dist_loss` in TensorBoard), which is seed 1. This rule uses no test image and was fixed before the runs. Seeds 0 and 3 broke.

| Seed | Max. distortion loss | 2DGS: PSNR | `baseline`: extracted | BEA-GS: extracted | BEA-GS: rendered | BEA-GS: PSNR |
|---|---|---|---|---|---|---|
| 0 | 1.43 | 23.15 | 99.4 / 77.9 / 73.1 | 99.9 / 97.4 / 95.9 | 100.0 / 98.3 / 94.8 | 23.00 |
| **1 (used)** | **0.010** | **31.36** | **99.7 / 92.5 / 87.6** | **99.9 / 97.3 / 95.8** | **100.0 / 98.3 / 95.7** | **31.34** |
| 2 | 0.028 | 31.35 | 99.6 / 90.0 / 84.8 | 99.9 / 97.4 / 95.9 | 100.0 / 98.3 / 95.2 | 31.57 |
| 3 | 3.25 | 21.76 | 93.9 / 72.0 / 68.4 | 99.9 / 87.3 / 85.8 | 99.2 / 78.5 / 76.8 | 21.79 |

Mip-NeRF 360 mean of BEA-GS with the `room` run of each seed:

| `room` seed | Extracted | Rendered | PSNR |
|---|---|---|---|
| 0 | 99.1 / 92.0 / 85.6 | 99.2 / 91.9 / 85.8 | 27.35 |
| **1 (used)** | **99.1 / 92.0 / 85.6** | **99.2 / 91.9 / 86.0** | **28.55** |
| 2 | 99.1 / 92.0 / 85.6 | 99.2 / 91.9 / 85.9 | 28.58 |
| 3 | 99.1 / 90.6 / 84.2 | 99.1 / 89.1 / 83.3 | 27.18 |
| paper | 99.1 / 92.0 / 85.8 | 99.2 / 89.8 / 85.3 | 29.1 |

## LLFF with lens distortion

The same settings on the original LLFF images, which have lens distortion, as in the paper: the **LLFF** column of the README. The ground truth is stretched to the size of these images. PSNR is measured on the same held-out views as above, but on the original instead of the warped images, so the two PSNR columns cannot be compared directly.

### baseline

Seed 0, signed densification gradients, opacity decay 0.999 instead of resets. Commits: base 11301bf, prepare 11301bf, evaluate 11301bf.

| Dataset | Scene | Extracted | Rendered | PSNR | Gaussians |
|---|---|---|---|---|---|
| LLFF | fern | 93.5 / 81.2 / 34.7 | 94.5 / 82.9 / 65.9 | 23.22 | 681,492 |
| LLFF | flower | 98.8 / 94.7 / 74.6 | 99.0 / 95.8 / 83.8 | 26.31 | 477,500 |
| LLFF | fortress | 98.3 / 91.5 / 69.3 | 99.7 / 98.2 / 88.9 | 28.26 | 477,819 |
| LLFF | horns | 99.2 / 91.3 / 73.3 | 99.7 / 96.4 / 85.2 | 24.28 | 487,674 |
| LLFF | leaves | 99.4 / 90.9 / 73.1 | 99.6 / 93.7 / 80.4 | 16.62 | 1,685,004 |
| LLFF | orchids | 98.4 / 90.9 / 83.2 | 98.7 / 92.2 / 85.9 | 18.98 | 1,048,400 |
| LLFF | trex | 96.2 / 75.7 / 69.7 | 98.6 / 89.4 / 87.8 | 22.39 | 383,082 |
| **LLFF** | **mean of 7/7** | **97.7 / 88.0 / 68.3** | **98.5 / 92.7 / 82.6** | **22.86** | |
| LLFF | paper | 97.2 / 86.8 / 66.4 | - | 25.0 | |

### full

Seed 0, signed densification gradients, opacity decay 0.999 instead of resets. Commits: base 11301bf, prepare 11301bf, finetune 11301bf, evaluate 11301bf.

| Dataset | Scene | Extracted | Rendered | PSNR | Gaussians |
|---|---|---|---|---|---|
| LLFF | fern | 94.8 / 84.0 / 40.1 | 94.5 / 82.6 / 68.5 | 23.21 | 587,864 |
| LLFF | flower | 99.1 / 96.3 / 83.1 | 98.8 / 94.9 / 78.4 | 26.24 | 404,859 |
| LLFF | fortress | 99.8 / 98.8 / 91.7 | 99.6 / 97.7 / 83.4 | 28.29 | 428,653 |
| LLFF | horns | 99.7 / 96.5 / 85.7 | 99.6 / 96.1 / 83.8 | 24.23 | 394,610 |
| LLFF | leaves | 99.7 / 94.5 / 83.0 | 99.6 / 93.5 / 79.9 | 16.69 | 1,250,490 |
| LLFF | orchids | 98.5 / 91.5 / 84.6 | 98.7 / 92.3 / 84.6 | 18.91 | 917,359 |
| LLFF | trex | 98.6 / 89.3 / 87.0 | 98.6 / 88.9 / 86.9 | 22.50 | 304,020 |
| **LLFF** | **mean of 7/7** | **98.6 / 93.0 / 79.3** | **98.5 / 92.3 / 80.8** | **22.87** | |
| LLFF | paper | 98.6 / 93.0 / 80.7 | 98.5 / 92.4 / 82.9 | 24.9 | |

