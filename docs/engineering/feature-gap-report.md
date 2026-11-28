# DepthRoom Feature-Gap Report

**Reviewed:** 2026-11-27

The dashboard accepts an equirectangular panorama, lets the user set the
room-height prior, displays six analyzed faces and a 3D preview, and links to
point-cloud and mesh PLY files. It now also links to a ZIP of raw and
room-constrained depth maps with a JSON manifest. The dashboard's display
controls do not change reconstruction settings.

The first-ranked feature is implemented: analysis now offers a downloadable
ZIP containing the raw and room-constrained depth maps plus a JSON manifest.
The output-profile proposal remains a candidate requiring separate product
requirements.

## Rank 1 — Downloadable depth and diagnostics bundle (implemented)

1. **User problem:** Users cannot inspect the raw or room-constrained depth
   values outside the dashboard, even though the backend already writes them.
2. **Expected behavior:** After analysis, offer one downloadable ZIP containing
   six raw `float32` NPY depth maps, six room-constrained NPY maps, and a JSON
   manifest with face order, dimensions, room-height prior, scale factors, and
   reconstruction diagnostics. NaNs remain intact. Exclude the original
   panorama and model files.
3. **UI changes:** Add a “Download depth and diagnostics” action beside the PLY
   downloads, with a brief description of the archive contents.
4. **Backend changes:** Package the response from existing per-face outputs,
   validate an opaque artifact identifier, and clean partial archives on
   failure. The archive is prepared with the analysis result so the UI can
   offer a direct download link.
5. **API changes:** Add a `diagnostics_url` response field and a download
   endpoint. This is additive to the existing response schema.
6. **Data requirements:** Raw and constrained per-face depth arrays, their
   dimensions, and the diagnostics already returned by analysis.
7. **Security implications:** The archive contains scene-derived image data.
   IDs must not expose filesystem paths; archive members must use fixed safe
   names; downloads must be limited to generated artifacts. The current API
   has no authentication, so deployments exposed beyond a trusted local
   network need an access-control decision.
8. **Testing requirements:** Verify archive members and array dtype/shape/NaN
   preservation, manifest fields, path traversal rejection, missing IDs,
   failure cleanup, and unchanged existing response fields.
9. **Complexity:** Medium.
10. **Dependencies:** Python standard library `zipfile`; NumPy is already a
    runtime dependency.
11. **Compatibility risks:** Additive response field and endpoint are low risk.
    Archive retention and disk use need a defined policy; existing generated
    outputs are retained indefinitely.
12. **Acceptance criteria:** A user can download one archive and reproduce all
    six raw and constrained depth maps with exact array values and inspect the
    included manifest. Existing analysis and PLY downloads continue to work.
13. **Recommendation:** Best first feature. It exposes useful existing
    outputs without changing reconstruction geometry.

## Rank 2 — Reconstruction output profiles

1. **User problem:** Every panorama currently generates a dense point cloud,
   a surface mesh, and both previews, even when a user only needs a quick
   preview or one output type.
2. **Expected behavior:** Offer named profiles such as “Preview” and “Full”.
   Each profile would define preview density and which downloadable artifacts
   to build. “Preview” must be clearly labeled as lower detail.
3. **UI changes:** Add a profile selector before upload analysis and show the
   selected profile in the result summary.
4. **Backend changes:** Validate a profile setting, skip unrequested artifact
   generation, and keep cleanup correct for each output combination.
5. **API changes:** Add an optional profile parameter with a backward-
   compatible default; responses must identify which artifacts were produced.
6. **Data requirements:** Existing panorama, detection, and depth outputs;
   no new input data.
7. **Security implications:** No new sensitive data, but increased parallel
   request pressure must be considered when profile selection changes runtime
   and memory use.
8. **Testing requirements:** Validate each profile, generated files, schema
   behavior, cleanup paths, preview geometry, and unchanged default output.
9. **Complexity:** Medium to high.
10. **Dependencies:** No new dependency expected.
11. **Compatibility risks:** API response fields and artifact availability
    vary by profile. Preview settings intentionally trade geometry density for
    speed and must not silently become the default.
12. **Acceptance criteria:** Each documented profile generates exactly its
    promised outputs, reports its settings, and preserves the current full
    behavior when omitted.
13. **Recommendation:** Defer until product requirements specify whether
    users want to skip the point cloud, mesh, or only reduce preview density.

The archive uses the existing API download access model and indefinite output
retention. It contains only fixed-name raw and constrained NPY maps and a JSON
manifest; source panoramas and model files are excluded. The output-profile
feature still needs a choice of which artifacts and detail levels users should
control.

## User decision — reconstruction output profiles (2026-11-28)

The user chose to keep reconstruction output profiles deferred. The current full-output behavior remains the only profile; no selector, profile parameter, or reduced-artifact mode is being added. Revisit only after a concrete preview/balanced/high-quality contract is specified.
