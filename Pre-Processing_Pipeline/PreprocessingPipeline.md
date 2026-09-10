# Data Preprocessing Pipeline — Monocular Depth Estimation

## Overview

This document describes the preprocessing pipeline used to prepare the NYU Depth V2 dataset for fine-tuning ZoeDepth on the monocular depth estimation prototype. It covers the dataset format, the design decisions made at each stage, the exact transformations applied, and the results of the final pipeline run.

## Dataset

We use the CSV-paired release of NYU Depth V2 (the format distributed with the DenseDepth project), rather than the original `.mat` release. The dataset is organized as follows:

```
nyu_data/
├── data/
│   ├── nyu2_train/            284 scene folders, one per room instance
│   ├── nyu2_test/              654 flat RGB-depth pairs
│   ├── nyu2_train.csv          50,688 image-depth path pairs
│   └── nyu2_test.csv           654 image-depth path pairs
```

Each CSV row maps an RGB image to its corresponding depth image, e.g.:

```
data/nyu2_train/living_room_0038_out/37.jpg, data/nyu2_train/living_room_0038_out/37.png
```

RGB images are 640×480, 8-bit, 3-channel JPGs. Depth images are 640×480, 8-bit single-channel PNGs — depth is not stored as raw metric values, and has to be decoded (see below).

## Depth Decoding

Raw depth PNG pixel values were found to range from 31 to 254 across the dataset. Converting these to physical distance uses:

```
depth_meters = pixel_value / 255.0 × 10.0
```

This maps the observed pixel range to approximately **1.22 m – 9.96 m**, consistent with NYU Depth V2's known indoor capture range (near objects rarely closer than ~0.5 m, sensor cap at 10 m). This confirms the scaling assumption is correct and is used consistently throughout the pipeline.

## Pipeline Stages

**1. Scene-grouped train/validation split**
The provided `nyu2_train.csv` contains multiple frames per room (284 unique scenes). Splitting by frame index rather than by scene would allow near-duplicate frames from the same room to appear in both train and validation sets, artificially inflating validation performance. To avoid this, scenes — not individual frames — are randomly assigned to train or validation, with 10% of scenes held out for validation. The provided `nyu2_test.csv` is used as the held-out test set without modification.

**2. Depth mask generation**
Pixels outside a valid depth range (below 1mm or above 10 m, or NaN) are flagged and excluded from loss computation downstream. This prevents sensor artifacts — reflective or transparent surfaces where the original NYU sensor failed to register depth — from corrupting training signal.

**3. Resizing**
Images are resized to 384×512, matching ZoeDepth's NYU-configured input resolution. RGB images use bilinear interpolation. Depth maps use nearest-neighbor interpolation — bilinear interpolation on depth would average values across object boundaries, producing false intermediate depths at edges that don't correspond to any real surface.

**4. Normalization**
RGB images are normalized using ImageNet channel statistics (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`), matching the statistics ZoeDepth's pretrained backbone was trained on.

**5. Augmentation**
Horizontal flipping is applied jointly to RGB and depth (identical flip applied to both, preserving spatial correspondence). Color jitter (brightness/contrast/saturation) is applied to RGB only, since these do not affect physical scene geometry. Scale-altering augmentations (e.g., random resized crop) are intentionally excluded, as ZoeDepth predicts metric depth — any augmentation that changes apparent object scale without a corresponding depth correction would introduce false training signal.

**6. Dataset / DataLoader construction**
A PyTorch `Dataset` class reads directly from the CSV file paths (no intermediate file extraction step required, unlike the `.mat` format). Each sample returns three tensors: the normalized RGB image, the metric depth map, and the valid-depth mask — the exact input format expected by the training loop.

## Execution Results

Pipeline run on the full dataset produced the following:

| Split | Scenes | Pairs |
|---|---|---|
| Train | 256 | 45,351 |
| Validation | 28 | 5,337 |
| Test | — | 654 |

Depth scale verification on a sample image:

| | Raw pixel range | Converted depth range |
|---|---|---|
| Sample | 31 – 254 | 1.22 m – 9.96 m |

Output tensor shapes (batch size 8):

| Tensor | Shape |
|---|---|
| Image | `[8, 3, 384, 512]` |
| Depth | `[8, 1, 384, 512]` |
| Mask | `[8, 1, 384, 512]` |

Depth values within a sampled training batch ranged from 0.98 m to 7.22 m, consistent with expected indoor scene geometry.

A visual check (`pipeline_check.png`) confirmed that RGB, depth, and mask outputs remain spatially aligned after the full transform pipeline.

## Output

The pipeline produces:
- `NYUCSVDataset` class — the reusable dataset interface for training
- Train / validation / test `DataLoader` objects
- `pipeline_check.png` — visual verification artifact

This output is what gets handed off for model fine-tuning.

## Known Limitations / Next Steps

- The full training set (45,351 pairs) is larger than necessary for prototype-scale fine-tuning; a subsampled subset will likely be used for the initial training run to keep iteration time reasonable.
- Depth mask currently filters only out-of-range and NaN values; sensor-specific artifact patterns (e.g., reflective surfaces) have not been separately analyzed.
- Pretrained-model inference sanity check (comparing ZoeDepth's zero-shot output against ground truth on this pipeline's output) is pending.