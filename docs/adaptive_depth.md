# Adaptive depth experiments

## Choosing a mode

Set DEPTHROOM_HIFI_DEPTH before starting the backend and select High or Ultra. The default remains fused. Inspect hifi_stats.depth.mode and global_prior.model in the response. Both experiments require DAP. A missing DAP model falls back to the normal tangent pipeline with the cube prior.

| Setting | Approach | Tradeoff |
|---|---|---|
| fused | Existing tangent alignment and Poisson reconstruction | Established reference |
| boundary | Calibrate full fusion using a robust local log-range ratio | Preserves local detail on average, still pays for tangent inference |
| adaptive | Use the global prior and a local RGB-conditioned depth estimate | Skips all 18 depth views, sacrifices boundary accuracy |

For boundary mode, a moving window estimates local scale drift between global and fused range. A second pass downweights rays whose log ratio disagrees with neighboring ratios. This limits the effect of foreground/background swaps. A bounded, smoothly varying correction scales the detailed surface. It never averages the two candidate depths across a silhouette. Room height calibration follows correction.

For adaptive mode, a local regression predicts log disparity from luminance. Depth variance gates the correction and local color-depth agreement controls its strength. Longitude wraps. Latitude clamps. Unsupported rays remain unknown. The mesh uses native geometry resolution by default. DEPTHROOM_MESH_OVERSAMPLE still overrides the factor. Detection, object refinement, cleanup, texture and export continue to run when enabled.

## Exploratory benchmark

100 Structured3D panoramas, one per scene, scene_03400 through scene_03499. Same ground truth and valid pixel counts across methods. The benchmark replays cached DAP and full-fusion predictions. The two new rows use the code in backend/app/hifi/adaptive.py. The adaptive row measures the depth field before downstream cleanup. The boundary row uses the existing cleaned fusion output. These are depth comparisons, separate from the GLB export test.

| Method | Median-aligned AbsRel ? | Area-weighted AbsRel ? | Unaligned AbsRel ? | Edge F1 ? |
|---|---:|---:|---:|---:|
| DAP | 0.03658 | 0.04118 | 0.04658 | 0.55024 |
| Full fusion (ours) | 0.04578 | 0.05188 | 0.05287 | 0.59984 |
| Adaptive | 0.03678 | 0.04139 | 0.04676 | 0.55460 |
| Boundary | 0.03910 | 0.04391 | 0.04834 | 0.59970 |

Boundary reduced mean aligned AbsRel by 14.6% across these scenes and won on 72 of 100. The paired difference was -0.00668 with a 95% bootstrap interval of [-0.01008, -0.00392]. Mean edge F1 changed by -0.000135 with an interval of [-0.00518, +0.00518]. Only 36 scenes improved in edge F1. Similar averages do not guarantee equal performance on every scene. DAP alone still has the lowest depth error.

Use this set for development only. An earlier local blending variant reduced edge F1 during development and was discarded. Validate on untouched scenes, real scans and translated viewpoints before making a novelty or deployment claim. Synthetic depth scores cannot certify unseen geometry, mesh topology or safe navigation.

## Reproduce

From the repository root, install the project dependencies and use Python with NumPy and OpenCV. The first command below summarizes the checked-in [per-scene results](adaptive_scores.csv) without downloading data or models.

~~~powershell
python -m scripts.adaptive_eval.summary docs/adaptive_scores.csv
$env:PYTHONPATH = "backend"
python -m scripts.adaptive_eval DATA_ROOT RESULTS_DIR > scores.csv
python -m scripts.adaptive_eval.export ballroom.jpg output fused
python -m scripts.adaptive_eval.export ballroom.jpg output adaptive
~~~

DATA_ROOT contains Structured3D/scene_*/2D_rendering/*/panorama/full with rgb_rawlight.png and depth.png in millimeters. RESULTS_DIR contains dap/per_sample.csv with an id column of relative RGB paths. Under dap/preds and ours/preds, each NPZ stores radial meters under range. Replace slashes in each ID with double underscores and .png with .npz. The dataset, weights and private prediction caches are excluded. The evaluator requires those caches to rescore images. Per-row refine_s includes only the new CPU operation, excluding model inference and export.

The evaluator accepts finite positive predictions on ground truth strictly between 0.1 and 10 m. Nearest-neighbor resizing preserves discontinuities. Aligned scores use the ratio of medians and clip predictions to the evaluation range. Unaligned AbsRel uses raw predictions without clipping. Boundary F1 uses six 512-pixel faces, a 0.08 edge threshold and three-pixel tolerance. Bootstrap intervals resample scene pairs 10,000 times with seed 42.

## 8K ballroom export

One successful run per mode in separate processes on an RTX 5060 Laptop GPU, High quality, 8192 by 4096 input, OPENBLAS_NUM_THREADS=1. Adaptive ran first. The export script times prepared RGB through GLB generation, excluding image decoding, detection, object crops, PLY, API transfer and browser rendering. Both used DAP. Earlier concurrent attempts encountered memory pressure and were excluded. These numbers describe single-user performance.

| Mode | Total seconds | Depth seconds | Mesh seconds | Observed triangles | GLB bytes |
|---|---:|---:|---:|---:|---:|
| fused | 127.46 | 80.14 | 21.08 | 1,500,000 | 54,288,412 |
| adaptive | 48.44 | 14.86 | 15.84 | 1,491,222 | 52,442,448 |

Adaptive took 62% less time in this comparison. Both outputs had finite range on all grid samples and contained observed and inpainted nodes. These checks cannot rule out holes from translated viewpoints. The export test also exposed a polar texture mismatch when the background atlas was smaller than the panorama. The fix retains angular coverage and pitch while using the actual atlas dimensions.

## Where depth error increases

The [latitude results](latitude_scores.csv) split each of the same 100 scenes into six bands. For each scene we use a shared valid mask and a single median scale per method across the whole panorama. We average absolute relative error within each band using cosine latitude weights, then average the 100 scene values. Negative latitude points down.

| Latitude | DAP | Full fusion | Adaptive | Boundary |
|---|---:|---:|---:|---:|
| -90 to -60 | 0.02577 | 0.02900 | 0.02554 | 0.02533 |
| -60 to -30 | 0.03495 | 0.04395 | 0.03507 | 0.03672 |
| -30 to 0 | 0.05279 | 0.06424 | 0.05312 | 0.05512 |
| 0 to 30 | 0.04963 | 0.06283 | 0.04984 | 0.05328 |
| 30 to 60 | 0.03221 | 0.04384 | 0.03253 | 0.03624 |
| 60 to 90 | 0.03063 | 0.04160 | 0.03075 | 0.03414 |

The two bands nearest the horizon account for 0.00608 of the 0.01070 excess area-weighted error of full fusion over DAP (56.9%). Boundary reduces that contribution to 0.00147. Adaptive is close to DAP throughout. These observations identify where to inspect local alignment. They do not establish the cause of the errors or justify choosing a latitude cutoff on the test set.

Run `python -m scripts.adaptive_eval.latitude DATA_ROOT RESULTS_DIR > latitude_scores.csv` with the same inputs as above. For each scene and method, summing area_share times area_abs_rel across the six bands reproduces the published area-weighted score within 1e-12 for all 400 pairs. The original cached full fusion predictions are labeled ours. Hybrid needs fresh tangent predictions and is outside this replay.
