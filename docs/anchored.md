# Anchored depth and translated views

Set `DEPTHROOM_HIFI_DEPTH=anchored` with `DEPTHROOM_GLOBAL_MODEL=dap` to try this experimental mode. The default stays unchanged. The high preset uses a 1536 × 768 range grid for full panoramas.

The ten-view hybrid estimate can drift on walls. Anchoring limits smooth-region changes to ±0.006 in log range relative to the adaptive prior. Where both estimates show a strong transition, the local estimate retains its full weight. Longitude wraps across the panorama seam.

The separate inpainted mesh extends behind cuts according to estimated parallax for a 0.5 scene-unit translation. At high quality the extra support reaches up to 18 grid pixels. This changes geometry without expanding the texture synthesis mask. A covered ray can still show incorrect color or depth. Hidden surfaces remain estimates.

## Depth evaluation

AbsRel and spherical area-weighted AbsRel use per-image median alignment and shared valid pixels. Raw AbsRel uses unaligned predictions. Lower error and higher edge F1 are better. Each scene contributes equally.

The [100-scene Structured3D replay](anchor_replay.csv) applies the anchor to cached boundary fusion. This isolates the blending rule and uses a different predictor from the ten-view export.

| Replay | AbsRel | Area AbsRel | Raw AbsRel | Edge F1 |
|---|---:|---:|---:|---:|
| Boundary | .039096 | .043915 | .048339 | .599702 |
| Anchored boundary | .037909 | .042718 | .047661 | .515247 |

The [ten-scene comparison](anchor_live.csv) samples every tenth scene starting at index 5 from the same 100 scenes. It reuses cached DAP predictions, runs ten live MoGe-2 views per scene, and applies the same cleanup to all three estimates. This is a paired development comparison on 1024 × 512 inputs.

| Method | AbsRel | Area AbsRel | Raw AbsRel | Edge F1 |
|---|---:|---:|---:|---:|
| Adaptive | .039133 | .042769 | .061722 | .557652 |
| Hybrid | .042157 | .045881 | .064720 | .656461 |
| Anchored | .038477 | .042027 | .061232 | .601416 |

Anchoring reduced mean AbsRel by 8.7% versus hybrid and improved all four metrics versus adaptive on this subset. Hybrid retained the highest edge F1. Keep hybrid available for scenes where fine boundaries matter.

## Three additional 8K panoramas

[Six exports](anchor_exports.json) used 8192 × 4096 inputs and ten tangent predictions each. [Coverage](anchor_coverage.csv) measures 1,572,864 rays per pose across six 512 × 512 faces, with observed and inpainted layers combined. Each scene has 18 translated positions at ±0.10, ±0.25 and ±0.50 along each axis, in scene units. No translation crossed the first observed surface. All six center views were covered.

| Scene | Hybrid fully covered | Anchored fully covered | Missed rays, hybrid → anchored |
|---|---:|---:|---:|
| Art Studio | 8/18 | 18/18 | 211 → 0 |
| Billiard Hall | 18/18 | 18/18 | 0 → 0 |
| Carpentry Shop 01 | 18/18 | 18/18 | 0 → 0 |

This comparison changes both depth and background support. It cannot attribute the gains to one change alone. Only one room exhibited gaps at baseline. These photographs have no reference depth. Export times include concurrent workloads and should not be used for speed comparisons.


## Reproduction

Use the [hybrid setup](hybrid.md) with DAP and MoGe-2 available. Run the hybrid baseline at commit `93e7481` and anchored exports on the updated code. Repeat the export for art_studio, billiard_hall and carpentry_shop_01 in separate scene directories. The depth commands use the first 100 test scenes and cached predictions under dap/preds and ours/preds.

~~~powershell
python -m scripts.adaptive_eval.export IMAGES/art_studio.jpg OUT/art_studio anchored
python -m scripts.adaptive_eval.coverage OUT --distances .1 .25 .5
python -m scripts.adaptive_eval.anchor_eval DATA RESULTS
python -m scripts.adaptive_eval.anchor_eval DATA RESULTS --live
~~~

See the [fine-edge evaluation](detail.md) for the detail mode, stricter edge measurements and six-room coverage comparison.
