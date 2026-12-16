# HiFi progress

Resume point for any later session. Status: todo / in progress / done / blocked.

## 0R resume state (16 Dec 2026, 11:16 NPT)
- Local folder: `C:\Users\LENOVO\Desktop\Depth-estimation-using-mono-camera`, branch `main`, clean
  except untracked `docker-compose.override.yml` (local HOME=/tmp workaround) and `panoramas_8k/`.
- Remotes: `origin` = team repo (fuseai-fellowship), `mine` = personal repo (Rameshwor34).
  The brief's name `personal` maps to the existing `mine`.
- `git fetch --all`: personal OK (`mine/main` 7f14e88, fast-forwarded local main to it);
  team **failed**: `fatal: could not read Username for 'https://github.com'` — the Linux shell
  has no credentials for the private team repo. Team main seen on GitHub in the owner's
  browser: `f2092a9` "Tested 16 overlapping views" (Prayushh), 136 commits, docs/ removed.
- Last 25 local commits: up to `e1bec3f Merge pull request #38` + personal PRs #1, #2.
- No previous `docs/hifi/` existed.
- Machine probe (`docs/hifi/logs/machine_probe.txt`): RTX 5060 Laptop 8 GB, driver 610.74,
  torch 2.14.1+cu132 CUDA available, gh installed, Docker CLI 29.5.3 but **engine not running**.

## Test baseline
- `python -m pytest backend\tests frontend\tests "EXIF pipeline\tests" --basetemp=.pytest_tmp`
  first failed at collection (import paths). With root conftest: 800 passed, 1 failed
  (`test_upload_cache_invalidation_and_reset`, stale). After fix: **801 passed**.

## Checklist
| Phase / branch | Status | Evidence | Commits |
|---|---|---|---|
| 0R resume | done | this file, logs/ | — |
| Upload fix | done (code); Docker repro pending engine | Dockerfile, compose | bf846ad |
| 0C panoramas | done: 50/50 valid 8192×4096 | panoramas_manifest.csv, previews/ | 33f439b |
| 0A UI-before screenshots | done | ui_before/ (jado, church_meeting_room) | 21f766d |
| Phase A audit | done | AUDIT.md, before/*/metrics.json | 81a7cf2 |
| hifi/audit-baseline delivery | done | personal issue #3, PR #4 | main 2246af7 |
| hifi/input-projection (B) | done | phaseB/, personal issue #5, PR #6 | main 0f7878a |
| hifi/textured-viewer (C) | done (delivery pending) | phaseC/*_before_after.jpg, phaseC/shots/render_report.json (144 FPS cap, RTX 5060 via D3D11) | 8271506..7e692a7 |
| hifi/depth-fusion (D) | todo | | |
| hifi/six-views (0B) | todo | | |
| hifi/mesh-quality (E) | todo | | |
| hifi/objects-occlusion (F) | todo | | |
| hifi/perf-eval (9, 10) | todo | | |
| docs/demo-video-readme (12) | todo | | |
| Team repo delivery | deferred by owner (personal repo only for now) | | |

## Phase E eval (gravity-aligned references, 2026-12-16)
| mesh | PSNR dB | SSIM | seam lon180 | FPS | MB | consistency median / p95 |
|---|---|---|---|---|---|---|
| church_meeting_room D | 23.69 | 0.763 | 1.17 | 71.9 | 56.1 | 0.71% / 4.04% |
| church_meeting_room E | 23.66 | 0.764 | 1.24 | 143.9 | 56.4 | 0.71% / 4.04% |
| jado D | 39.15 | 0.983 | 3.40 | 143.9 | 29.6 | 2.35% / 106% |
| jado E | 39.06 | 0.983 | 3.95 | 71.9 | 33.6 | 1.59% / 6.9% |
Status: church reprojection (23.7 dB / 0.76) is still BELOW the 32 dB / 0.95 thresholds (not weakened); jado passes reprojection but fails seam and p95 consistency (partial coverage). E improves jado consistency (p95 106% -> 6.9%). Next: investigate church PSNR (unobserved down view, lighting/colour path), seam at lon +-180.

## Phase F (2026-12-16)
- Background layer (visibility-driven, `inpainted` node), nadir inpaint, object refinement + YOLO-World, gnomonic polar caps, viewer LOD bias −0.75, linear-light reference.
- church_meeting_room: 32.21 dB / 0.9496 mean (horizontal views 32.4–35.5 dB, ≥ 0.964; up 29.8/0.914, down 27.6/0.898 below threshold); jado 38.29 / 0.980.
- Full test suite on the laptop: 853 passed (before the cap/visibility commits; re-run in perf-eval).
- Blocked/logged: none. Disk on C: was at 4.6 GB free; regenerable caches (pip, npm, NuGet, shader caches) were cleared at the user's request.
