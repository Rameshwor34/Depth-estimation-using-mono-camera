# Fine edge restoration in panoramic depth

On ten Structured3D scenes, fine improved mean edge F1 over hybrid by 0.0335 at three pixels and 0.0267 at one pixel. Precision improved while recall fell. Mean aligned depth error was nearly identical to detail. These are exploratory, paired development results.

## Method

Select `DEPTHROOM_HIFI_DEPTH=fine` and `DEPTHROOM_GLOBAL_MODEL=dap`. The default stays unchanged. The method reuses the ten tangent predictions, global DAP estimate and background strategy from [detail](detail.md). For full high-quality panoramas the depth grid is 1536 × 768.

Let C be the cleaned detail range and R the locally calibrated tangent estimate used inside the detail blend. For pixels with both ranges finite and positive, compute

~~~text
D = log(R) - log(C)
F = C exp(0.75 (D - mean_valid(D)))
~~~

The local mean uses an 11 × 11 box at high quality. Longitude wraps and latitude clamps. A constant log-scale offset cancels. Invalid reference pixels keep C. Pixels changed by optional object refinement are excluded from the reference. The restoration runs before meshing. It can reintroduce erroneous fine structures where the tangent estimate is noisy.

## Paired evaluation

The tuning set uses rows 5, 15, …, 95 from the existing first-100 Structured3D panorama-17 manifest. The comparison uses rows 2, 12, …, 92, counting from zero. The comparison scenes were excluded from this tuning sweep, but all 100 scenes contributed to earlier development. This is not a blind test set. Each 1024 × 512 input uses a cached DAP prior and ten live MoGe-2 predictions shared by all three methods. The final rerun scored all methods directly in one process per split.

| Method | AbsRel | Area AbsRel | Raw AbsRel | Precision | Recall | F1 at 3 px | F1 at 1 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | .036181 | .042178 | .046094 | .628522 | .634521 | .624122 | .429829 |
| Detail | .035426 | .040793 | .045549 | .642565 | .597514 | .614986 | .423902 |
| Fine | .035425 | .040792 | .045541 | .725190 | .614618 | .657647 | .456546 |

[Scene scores](fine_live.csv) use a shared valid mask. AbsRel and spherical area-weighted AbsRel use median alignment. Raw AbsRel uses unaligned range. The edge metric compares Canny detections on normalized log depth on six 512 × 512 cube faces. Precision and recall use three pixels. Each scene contributes equally to the means.

![Paired per-scene changes and mean confidence intervals](fine_changes.png)

[Paired intervals](fine_stats.csv) use 20,000 scene bootstrap resamples, seed 42, and the 2.5th and 97.5th percentiles. F1 improved over hybrid in 8/10 scenes at three pixels (95% interval for the mean difference +.0119 to +.0575) and 9/10 at one pixel (+.0111 to +.0445). Mean recall fell by .0199. Scene 03462 lost at both tolerances and had the largest AbsRel increase over detail.

The mean AbsRel change versus detail was −.0000017 (interval −.0000402 to +.0000528). No equivalence margin was specified. The sample is small and the intervals do not account for repeated development on the dataset or multiple comparisons.

## Tuning ablation

[Per-scene ablation](fine_ablation.csv) uses the ten tuning scenes. The uncentered variant omits subtraction of the local mean. The centered residual gave up a small amount of F1 compared with the uncentered blend to retain depth accuracy.

| Restoration | AbsRel | Area AbsRel | F1 at 3 px |
|---|---:|---:|---:|
| None (detail) | .038471 | .042018 | .628924 |
| Uncentered, 0.75 | .038648 | .042107 | .699524 |
| Centered, 0.35 | .038441 | .041971 | .665071 |
| Centered, 0.55 | .038437 | .041960 | .685188 |
| Centered, 0.75 | .038434 | .041951 | .697655 |

## Nine 8K panoramas

The [18 export records](fine_exports.json) cover nine 8192 × 4096 inputs. Each method used ten tangent predictions and a 1536 × 768 range grid. The six previous detail exports were reused from [the earlier study](detail.md). Colorful Studio, Comfy Cafe and Entrance Hall are new. All nine fine exports and all three new detail baselines were regenerated. Concurrent workloads preclude a speed comparison.

Each room has one center view and 18 translations at ±0.10, ±0.25 and ±0.50 scene units on each axis. The historical CSV column suffix does not imply calibrated meters. Each view samples six 512 × 512 faces. No translation crossed the first observed surface. The [paired summary](fine_summary.csv) and [raw counts](fine_coverage.csv) distinguish observed geometry from the combined mesh.

| Coverage measure | Detail | Fine |
|---|---:|---:|
| Fully covered poses in original six rooms | 114/114 | 114/114 |
| Fully covered poses in new rooms | 55/57 | 57/57 |
| Fully covered poses overall | 169/171 | 171/171 |
| Missed rays after background support | 9 | 0 |
| Missed rays on observed mesh alone | 5,243,135 | 6,220,738 |

All nine detail misses were in Comfy Cafe at the two largest sideways offsets. This failure informed the geometry change. For full panoramas, fine extends the background cap from 24 to 48 rows at each pole at high quality, without expanding the texture synthesis mask. The test changes both restoration and background support, so it cannot isolate their respective contributions. The combined mesh covered all samples, but observed-only misses increased by 18.6%. More rays depend on inferred geometry. These photographs lack reference depth and translated images, so coverage cannot establish hidden-surface accuracy.

## Reproduction

Use the [hybrid setup](hybrid.md) with the Structured3D root in DATA and the first-100 manifest and cached DAP predictions under RESULTS/dap. Set PYTHONPATH to include backend and the repository root. Use a clean OUT directory. The live comparison and ablation each select ten rows with stride ten.

~~~powershell
python -m scripts.adaptive_eval.anchor_eval DATA RESULTS --live --fine --restore --offset 2 > live.csv
python -m scripts.adaptive_eval.anchor_eval DATA RESULTS --live --fine --restore --offset 5 --ablation > ablation.csv
python -m scripts.adaptive_eval.paired_stats live.csv stats.csv
python -m scripts.adaptive_eval.plot_fine live.csv changes.png
$rooms = "colorful_studio","comfy_cafe","entrance_hall","blender_institute","carpentry_shop_01","art_studio","bank_vault","billiard_hall","cinema_lobby"
foreach ($room in $rooms) {
    New-Item -ItemType Directory -Force "OUT/$room" | Out-Null
    foreach ($mode in "detail","fine") {
        python -m scripts.adaptive_eval.export "IMAGES/$room.jpg" "OUT/$room" $mode
        if ($LASTEXITCODE) { throw "Export failed" }
    }
}
python -m scripts.adaptive_eval.coverage OUT --distances .1 .25 .5 > coverage.csv
python -m scripts.adaptive_eval.paired_coverage coverage.csv summary.csv
~~~

The rerun used an RTX 5060 Laptop GPU, PyTorch 2.14.1+cu132, NumPy 2.5.4, OpenCV 5.1.0 and ModernGL 5.13.0. The local DAP checkpoint SHA-256 was `247f33754976cae1f76cb9a3b9737f336575e8cbd121c382ab1bff18387bc7d3`. The MoGe-2 ViT-L normal checkpoint SHA-256 was `280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01`.

## Limits on publication claims

The paired development results justify testing the method on independent data. A publication study still needs a frozen protocol with a predeclared depth noninferiority margin, independent scenes from additional datasets, comparisons to external methods and translated views with reference imagery. Include precision and recall separately and evaluate disocclusion quality as well as empty rays. These experiments alone cannot establish generalization or venue readiness.
