# Phase A audit: upload to rendered pixels (standard pipeline, before HiFi work)

Commit audited: `7f14e88` (personal `main`). Measurements: `scripts/hifi/baseline.py`, run on the
RTX 5060 laptop on 16 Dec 2026; raw numbers in `docs/hifi/before/<image>/metrics.json`.
Images: `jado.jpg` (2047×708, the owner's church panorama: its per-face depth ranges
3.67–16.35 / 3.58–8.17 / 3.97–9.55 / 5.30–11.14 / 4.86–6.99 / 0.60–4.08 m match the "observed
defects" list exactly), `docs/_assets/inputs/room.png` (1774×887), Poly Haven
`church_meeting_room` and `chapel_day` (8192×4096).

## 1. Input decoding
| Step | Where | Finding |
|---|---|---|
| Upload cap | `backend/app/core/config.py:12` | 100 MB (`MAX_UPLOAD_BYTES`). |
| Decode | `backend/app/api/routes.py:220-242` | Pillow, `convert("RGB")`. No resize, no JPEG re-encode of the source. |
| EXIF orientation | `routes.py:235-242` | Not applied (`ImageOps.exif_transpose` absent). Panoramas are normally untagged; low risk. |
| Max size | `routes.py:233` | `DecompressionBombWarning` is raised as an error: Pillow's default limit (~89.5 Mpx) rejects 16384×8192 (134 Mpx). 8192×4096 (33.5 Mpx) passes. |
| Re-encode for display | `routes.py:141-145` | Faces and depth previews go to the browser as JPEG q=88. |

## 2. ERP → cube
| Item | Where | Finding |
|---|---|---|
| Face size | `backend/app/vision/panorama_projection.py:77` | Fixed **512 px**, 90° FOV, for every input size. |
| Mapping | `panorama_projection.py:67-68` | Assumes 360°×180° (`map_y = (0.5 - lat/π)·H`). No aspect check. |
| Half-pixel | `panorama_projection.py:67-68` | Continuous coordinates use pixel-edge origin but `cv2.remap` treats integers as pixel centres: a constant 0.5 px shift. |
| Kernel | `panorama_projection.py:122` | `INTER_LINEAR` (no Lanczos/bicubic). |
| Wrap / poles | `panorama_projection.py:123` | `BORDER_WRAP` wraps **both** axes, so the zenith samples blend the bottom row (nadir) into the top row. Longitude wrap is correct. |

## 3. Depth
| Item | Where | Finding |
|---|---|---|
| Model | `backend/app/vision/depth_anything_v2.py:29,64` | Depth Anything V2 **metric Hypersim ViT-B** (`DEPTH_ANYTHING_V2_ENCODER`, default `vitb`). |
| Network input | `backend/vendor/.../dpt.py:188-201` | `infer_image(input_size=518)`: every face is resized to 518 px on the short side, output resized back to the face size. |
| Output type | Hypersim metric head | **Planar z-depth** per face, metres. |
| Per-face scaling | `backend/app/vision/pointcloud.py:147-260` (`align_depth_maps`), called from `room_layout.py:16` | One log-scale + linear tilt per face fitted to the 12 shared edges, computed on **radial** range; no shift term, no overlap (90° faces share only an edge). Then one global room-height scale. |

## 4. Geometry
| Function | Where | What it does |
|---|---|---|
| Unprojection | `pointcloud.py:668-760` (`stitch_surface_mesh`) | Planar z × pinhole ray per face; per-vertex RGB from the 512 px face. |
| `_weld_cube_seams` | `pointcloud.py:860,871` | Union-find welding of near-coincident boundary vertices across faces (tolerance 0.15 m / 4 %). |
| `snap_depth_to_shell` | `backend/app/vision/room_shell.py:294` | Snaps pixels within 4 % of one of 8–11 fitted planes onto the plane along the ray, grows regions, feathers 6 px. Planes only: no curved primitive. |
| `estimate_background_layers` | `backend/app/vision/layered_depth.py:79` | Grey-scale opening of inverse depth (101 px kernel) to invent a background layer behind occluders, inpainted colour; **merged into the same mesh** (`layered_depth.py:146-170`) with no label. |
| Depth masking / cutting | `pointcloud.py:440-454` (`_smooth_depth_mask`) | Drops every vertex whose log-depth differs from any 4-neighbour by > 0.05: a hard per-pixel cut. Plus triangle log-span and stretch limits (`pointcloud.py:668-700`). |
| Smoothing / decimation | — | None beyond the 6 px feather in the shell snap; decimation is a fixed pixel stride (`routes.py:389`: 1–3 px full mesh, 6 px preview). |

## 5. Display
| Item | Where | Finding |
|---|---|---|
| Renderer | `frontend/app.py:348-410,655` | Plotly `Mesh3d`, `vertexcolor` (per-vertex colour), 475 px high, transparent background. |
| Payload | `routes.py:446`, `reconstruction.py:35` | Preview mesh at stride 6: ~45 k vertices, ~87 k triangles, ≈5.4 MB of JSON lists. |
| Colour density on screen | — | 512 px / 90° / stride 6 = **0.95 colour samples per degree**; the 8K source has **22.8 px/degree** (24× more). |

## Hypotheses

| # | Verdict | Evidence |
|---|---|---|
| H1 per-vertex colour ties sharpness to mesh density | **CONFIRMED** | Browser mesh carries 0.95 colour samples/° (church_meeting_room metrics `H1_display`); source has 22.76 px/°. Even the full PLY (stride 1) has only 5.69/°. Under zoom each triangle interpolates three colours, so detail is capped by vertex spacing, not the image. |
| H2 512 px faces discard detail | **CONFIRMED** | `faces.angular_detail_kept_fraction`: 0.196 for 8192-px inputs (512 vs ceil(W/π)=2608), 0.785 for jado (512 vs 652). |
| H3 input not a true 2:1 ERP | **CONFIRMED for jado, REJECTED for Poly Haven** | jado 2047×708, H/W 0.346 → v_fov 124.5° if horizontally complete; code maps it to 180°, stretching latitude ×1.446 and pushing the image's bottom rows to the nadir. This is why the Down view converges radially. All 50 Poly Haven images are exact 2:1 (manifest). |
| H4 independent per-face depth disagrees | **CONFIRMED** | Relative range disagreement at shared edges, raw: median 34 % / p95 86 % (church_meeting_room), 13 % / p95 >100 % (jado). After the existing edge alignment: median 7.3 % / p95 18 % and 8.3 % / p95 42 %. Target is ≤ 2 % / ≤ 6 %. |
| H5 shell snap forces a box prior | **CONFIRMED** | Snap moves 42 % (church) / 25 % (jado) of pixels by > 1 % along their rays, p99 ≈ 6 %, using only planes (8–11). Arched and vaulted regions have no curved primitive to snap to. Snap off changes triangle count by < 1 % and slightly reduces curtain triangles on church_meeting_room. |
| H6 planar z treated as radial | **REJECTED** | `align_depth_maps` converts to radial range before comparing (`pointcloud.py:197-205`); at a shared 90° cube edge the planar depths of both faces are mathematically equal, and the measured planar and radial disagreements are identical. The mesh unprojects planar z with the matching pinhole ray, which is correct. |
| H7 curtains and sawtooth cuts | **CONFIRMED** | Cutting is per-pixel and binary (`_smooth_depth_mask`): silhouettes follow the 512-px pixel grid at stride 1–3, so edges are stepped. 0.07–0.13 % of triangles still have an edge longer than 5 % of their range (curtains), and the unlabelled background layer adds protruding inpainted surfaces. |

## Consequences for the plan
1. Texture must come from the original panorama, not from per-vertex colour (H1, H2): ERP tiles at native resolution with UVs.
2. Detect vertical coverage before projection (H3).
3. Replace edge-only scale alignment with overlapping views, radial disparity, joint affine (H4).
4. Default `snap_depth_to_shell` off for the HiFi path; use residual-gated planar regularisation (H5).
5. Cut triangles by range jump **and** grazing angle; keep the background layer in its own, labelled node (H7).
