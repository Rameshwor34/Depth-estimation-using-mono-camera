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
