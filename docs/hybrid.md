# Hybrid reconstruction pilot

Set DEPTHROOM_HIFI_DEPTH to hybrid before starting the backend and select High or Ultra. The existing fused default is unchanged. Use adaptive for the lowest latency among these three options. Hybrid is experimental.

## What changed

Hybrid uses the adaptive global depth map as a fallback. Eight equatorial views and two polar views supply local detail for full panoramas. Partial panoramas use up to eight views and skip insufficiently observed crops. A four-iteration robust alignment estimates one affine disparity transform per view from at most 60,000 sampled overlap pairs. Squared confidence weights reduce mixing at uncertain edges. Local range then receives the smooth scale correction from boundary mode. Where support is weak, the renderer uses the adaptive prior. This avoids the dense Poisson solve and oversampling before mesh simplification.

The hybrid background now uses the mesh cut threshold (default 0.06 in log range) and a two-cell margin around candidate holes. The margin supplies neighboring vertices for triangles that would otherwise be discarded. Longitude wraps, while floor and ceiling stay separate. The added geometry remains in the inpainted node. It costs time and increases file size. The DAP loader also releases temporary checkpoint dictionaries before moving weights to the device.

## Results and limits

[Per-scene measurements](hybrid_scores.csv) and [final GLB coverage](hybrid_coverage.csv) include the earlier hybrid variant for comparison.

| Mode | Median seconds on real interiors | Mean aligned AbsRel on synthetic scenes | Mean edge F1 on synthetic scenes |
|---|---:|---:|---:|
| Adaptive | 8.42 | 0.02370 | 0.40588 |
| Boundary | 46.31 | 0.02639 | 0.40434 |
| Hybrid before guard | 13.15 | 0.02430 | 0.46357 |
| Hybrid | 17.39 | 0.02430 | 0.46357 |

Real interiors were Billiard Hall, Church Meeting Room and Art Studio. Synthetic development scenes were Structured3D 03400, 03420 and 03440. On this small sample hybrid cut median time by 62.5% versus boundary. Adaptive had the lowest mean depth error. Hybrid led on edge F1 in two of three synthetic rooms. These are single runs, with the revised hybrid measured separately. They cannot establish statistical superiority or publication novelty.

At the capture point, the original hybrid left 152, 494 and 1,427 uncovered samples respectively on the three real rooms. With the guard, no samples were missed in any of the six scenes from either the center or a 0.1-unit shift along X. Each test rasterized all exported triangles on six 512-square faces, including both poles, with face culling disabled. This tests geometric coverage of 1,572,864 directions per pose. It does not verify textures, browser culling, occluded geometry, or untested viewpoints. The observed-only counts remain unchanged. The additional coverage is synthesized.

## Reproduce the pilot

Use the cache layout in [the depth benchmark](adaptive_depth.md). Supply the three 8K JPEGs in IMAGES. Use a fresh CACHE directory. Set PYTHONPATH to backend and OPENBLAS_NUM_THREADS to 1. The coverage script additionally needs ModernGL and an OpenGL 3.3 context.

~~~powershell
python -m scripts.adaptive_eval.compare IMAGES CACHE DATA_ROOT RESULTS_DIR --prepare
python -m scripts.adaptive_eval.compare IMAGES CACHE DATA_ROOT RESULTS_DIR --stop 6
python -m scripts.adaptive_eval.coverage CACHE
~~~

Use --start N --stop N+1 with numeric bounds to isolate each case in a separate process on memory-limited systems. The first three cases use real photos. The remaining cases sample every twentieth ID from the saved 100-scene CSV. Use --hybrid-only for a targeted rerun. The pre-guard rows are historical.

On an RTX 5060 Laptop GPU, the 8K batch initially hit memory limits. This pilot instead decodes the real JPEGs to 1024 by 512, uses cached DAP global predictions, live warmed MoGe-2 at 280 pixels, a 768-wide geometry grid, a 375,000-triangle target and 1024-pixel texture tiles. The timer covers run_hifi through GLB generation. It excludes global inference, image loading, model warmup, detection, object refinement, PLY and browser rendering. Timings cannot be compared directly to the 8K ballroom test. The next validation should use independent scenes, repeated full-resolution runs and real translated-view reference images.

## Camera movement stress test

Run `python -m scripts.adaptive_eval.coverage CACHE --distances 0.1 0.25 0.5` on the same six saved pilot exports per mode. The [342 measurements](hybrid_offsets.csv) include the center and both signs of each axis at each distance. Each translated column below counts poses with zero uncovered samples across the observed and inpainted layers, out of 36. The center has six poses.

| Mode | Center | 0.10 | 0.25 | 0.50 |
|---|---:|---:|---:|---:|
| Adaptive | 0/6 | 0/36 | 1/36 | 3/36 |
| Boundary | 1/6 | 6/36 | 6/36 | 6/36 |
| Hybrid | 6/6 | 34/36 | 30/36 | 24/36 |

The two hybrid misses at 0.10 were in Church Meeting Room. Negative X missed eight samples and negative Z missed two. Small translations can still reveal cracks.

The largest failure occurred in scene 03420 along positive X. At 0.25, hybrid missed 641,743 of 1,572,864 samples (40.8%). The camera path intersected the observed mesh at 0.2413 units for hybrid, 0.2411 for adaptive and 0.2466 for boundary. Both larger offsets moved past that surface in all three modes. These cases remain in the table. A viewer should check the camera path against observed triangles before accepting a translation. Extending the background alone cannot ensure valid camera positions.

The first_observed_hit_m column records the nearest positive two-sided triangle intersection along the movement ray. A blank indicates the center or no observed intersection, which can occur at a mesh gap. Offsets use model coordinates with nominal meter units. Physical scale and hidden surfaces remain unverified.

## Inside camera collision

The four Inside presets constrain interactive movement against the observed mesh. A sphere of radius 0.02 model units sweeps from the last rendered eye to the requested eye. At contact the viewer shortens the movement and shifts the orbit target equally. This preserves the viewing direction and allows retreat. The inpainted layer supplies visual coverage only. Exterior presets and fixed evaluation shots retain their original positions.

Run `node scripts/adaptive_eval/test_collision.mjs` for synthetic checks, or append a path to the pilot scene_03420/hybrid_high.glb for the real regression. With the viewer's X reflection applied, the original 0.25 and 0.50 moves now stop at 0.22133 along data +X, before the 0.24133 intersection. The table above deliberately measures unconstrained positions.

The guard uses the exported surface. Missing triangles wider than the camera diameter may still permit passage. The radius is a model-space tolerance, not a guarantee of physical clearance.
