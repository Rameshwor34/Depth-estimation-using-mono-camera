# Fine edges with anchored depth

Set `DEPTHROOM_HIFI_DEPTH=detail` and `DEPTHROOM_GLOBAL_MODEL=dap` to try the experimental mode. The default and the previous anchored path stay unchanged.

The anchored method can flatten a narrow object when the global prediction misses its boundary. The new method estimates a smooth scale correction for the ten-view hybrid map using a 15 × 15 window at high quality. It downweights large disagreements with the neighborhood in log range. The geometric mean of this corrected map and the anchored estimate keeps part of the local discontinuity. If only one estimate is valid, that sample passes through. Longitude wraps at the seam.

The mesh uses the same cut threshold, two-pixel guard and 0.5-unit background extension as anchored. Extra support is in the inpainted layer. The observed mesh remains separate.

## Depth and edge measurements

These are development comparisons. The same ten examples helped select the blend. All methods share a valid mask per scene. The report averages scene scores equally. AbsRel and area-weighted AbsRel use median alignment. Raw AbsRel uses unaligned range. Lower error and higher edge F1 are better.

The [100-scene replay](detail_replay.csv) applies each rule to cached boundary fusion on Structured3D. It isolates the blending change without repeating live inference.

| Method | AbsRel | Area AbsRel | Raw AbsRel | Edge F1 |
|---|---:|---:|---:|---:|
| Boundary | .039096 | .043915 | .048339 | .599702 |
| Anchored boundary | .037909 | .042718 | .047661 | .515247 |
| Detail boundary | .037862 | .042689 | .047489 | .571669 |

Edge F1 increased over anchored in 91 of 100 scenes. AbsRel increased in 20 scenes despite the small average improvement.

The [ten-scene comparison](detail_live.csv) uses 1024 × 512 Structured3D inputs and the production cleanup sequence. Edges are measured on six 512 × 512 cube faces. Precision and recall use a three-pixel tolerance. F1 is also measured at one pixel to check localization.

| Method | AbsRel | Area AbsRel | Raw AbsRel | Precision | Recall | F1 at 3 px | F1 at 1 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive | .039133 | .042769 | .061722 | .619906 | .512358 | .557652 | .398049 |
| Hybrid | .042157 | .045881 | .064720 | .640862 | .683338 | .656461 | .465240 |
| Anchored | .038477 | .042027 | .061232 | .630474 | .581707 | .601416 | .421308 |
| Detail | .038471 | .042018 | .061270 | .640799 | .626691 | .628924 | .442829 |

Detail recovered about half the F1 lost between hybrid and anchored. Recall accounts for most of the gain. Eight scenes improved at three pixels. Aligned error stayed essentially level, with three scenes regressing. Raw error increased by .000038 on average. Hybrid still has the best edge scores and higher depth error.

## Six 8K panoramas

The [export records](detail_exports.json) cover 8192 × 4096 inputs with 1536 × 768 high-quality depth grids. Bank Vault, Blender Institute and Cinema Lobby extend the [original comparison](anchored.md). The original three anchored results were reused. All six detail exports were regenerated after the pole fix. Concurrent workloads make timings unsuitable for speed comparisons.

The [coverage test](detail_coverage.csv) samples 1,572,864 rays per pose on six cube faces. Each room has a center pose plus translations along both signs of each coordinate axis at 0.10, 0.25 and 0.50 scene units. The CSV retains the historical offset column names. The photographs have no ground-truth depth.

Before polar support, [detail without caps](detail_uncapped.csv) missed 37 rays in Blender Institute and one in Carpentry Shop. All were on the upward face. The background mesh previously excluded both pole vertices. Full panoramas now fill the outermost 24 rows at each pole at high quality and retain finite caps. The texture synthesis mask stays unchanged. Cropped panoramas skip this extension.

| Fully covered poses | Anchored | Detail |
|---|---:|---:|
| Centers | 6/6 | 6/6 |
| Original three rooms, translated | 54/54 | 54/54 |
| New three rooms, translated | 48/54 | 54/54 |
| Total | 108/114 | 114/114 |

Anchored missed 38 rays, all in Blender Institute. Final detail missed zero across the sampled poses. The observed-only miss count was unchanged in every pose between the uncapped and capped detail runs. The extra coverage comes from the inpainted layer. This test cannot verify hidden texture accuracy or guarantee coverage at untested positions.

## Reproduction

Follow the [anchored setup](anchored.md). The live evaluation uses every tenth sample starting at index five. Each method shares the same cached DAP prior and the same ten fresh MoGe-2 views where applicable. The live run here saved those intermediate arrays before scoring to allow multiple blends to reuse identical predictions.

~~~powershell
python -m scripts.adaptive_eval.anchor_eval DATA RESULTS
python -m scripts.adaptive_eval.anchor_eval DATA RESULTS --live --fine
foreach ($mode in "anchored","detail") {
    foreach ($room in "bank_vault","blender_institute","cinema_lobby","art_studio","billiard_hall","carpentry_shop_01") {
        New-Item -ItemType Directory -Force "OUT/$room" | Out-Null
        python -m scripts.adaptive_eval.export "IMAGES/$room.jpg" "OUT/$room" $mode
        if ($LASTEXITCODE) { throw "Export failed" }
    }
}
python -m scripts.adaptive_eval.coverage OUT --distances .1 .25 .5
~~~

The [fine restoration study](fine.md) compares a post-cleanup correction against both detail and hybrid.
