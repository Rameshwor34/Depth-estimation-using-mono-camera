import warnings

import numpy as np
import pytest
from PIL import Image

from app.vision import layered_depth, reconstruction_diagnostics


def test_layered_mesh_reports_welds_from_both_layers(monkeypatch):
    points = np.zeros((3, 3), dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.uint8)
    triangles = np.zeros((1, 3), dtype=np.int32)
    results = iter(
        [
            (points, colors, triangles, 7),
            (points, colors, triangles, 11),
        ]
    )

    monkeypatch.setattr(
        layered_depth,
        "stitch_surface_mesh",
        lambda *args, **kwargs: next(results),
    )

    _, _, _, welded = layered_depth.stitch_layered_surface_mesh(
        {}, {}, {}, {"front": np.ones((2, 2), dtype=np.float32)}, stride=1
    )

    assert welded == 18


@pytest.mark.parametrize(
    "depth",
    [
        np.array([[1.0, np.nan], [np.inf, 3.0]], dtype=np.float32),
        np.full((3, 4), np.nan, dtype=np.float32),
        np.array([[np.nan, np.inf], [-np.inf, 0.0]], dtype=np.float32),
    ],
)
def test_depth_preview_handles_nonfinite_or_invalid_values_without_warnings(depth):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        preview = reconstruction_diagnostics._depth_preview(depth)

    assert not caught
    assert preview.mode == "RGB"
    assert preview.size == (depth.shape[1], depth.shape[0])


def test_failed_face_diagnostics_does_not_leave_partial_output(
    tmp_path, monkeypatch
):
    directions = ("front", "right", "back", "left", "up", "down")
    views = {direction: Image.new("RGB", (8, 8), (100, 120, 140)) for direction in directions}
    depths = {
        direction: np.full((8, 8), 2.0, dtype=np.float32)
        for direction in directions
    }
    output_dir = tmp_path / "face_diagnostics"

    def fail_stitch(*args, **kwargs):
        raise RuntimeError("injected point-cloud failure")

    monkeypatch.setattr(
        reconstruction_diagnostics, "stitch_point_cloud", fail_stitch
    )

    with pytest.raises(RuntimeError, match="injected point-cloud failure"):
        reconstruction_diagnostics.save_face_diagnostics(
            views, depths, depths, output_dir, stride=3
        )

    assert not output_dir.exists()
    assert not list(tmp_path.glob(".face_diagnostics.tmp-*"))

def test_face_diagnostics_publishes_complete_output_on_success(
    tmp_path, monkeypatch
):
    directions = ("front", "right", "back", "left", "up", "down")
    views = {
        direction: Image.new("RGB", (2, 2), (100, 120, 140))
        for direction in directions
    }
    depths = {
        direction: np.full((2, 2), 2.0, dtype=np.float32)
        for direction in directions
    }
    points = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float32)
    colors = np.full((3, 3), 128, dtype=np.uint8)

    monkeypatch.setattr(
        reconstruction_diagnostics,
        "stitch_point_cloud",
        lambda *args, **kwargs: (points, colors),
    )

    png_compression_levels = []
    original_image_save = Image.Image.save

    def recording_image_save(self, fp, *args, **kwargs):
        if str(fp).lower().endswith(".png"):
            png_compression_levels.append(kwargs.get("compress_level"))
        return original_image_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", recording_image_save)

    output_dir = tmp_path / "face_diagnostics"
    result = reconstruction_diagnostics.save_face_diagnostics(
        views, depths, depths, output_dir, stride=1
    )

    assert output_dir.is_dir()
    assert (output_dir / "summary.json").is_file()
    assert (output_dir / "README.txt").is_file()
    assert len(list(output_dir.glob("*_point_cloud.ply"))) == 6
    assert result["directory"] == str(output_dir)
    assert set(result["faces"]) == set(directions)
    assert len(png_compression_levels) == 18
    assert png_compression_levels == [1] * 18
    assert not list(tmp_path.glob(".face_diagnostics.tmp-*"))


def test_face_diagnostics_refuses_existing_output_directory(tmp_path):
    directions = ("front", "right", "back", "left", "up", "down")
    views = {
        direction: Image.new("RGB", (2, 2))
        for direction in directions
    }
    depths = {
        direction: np.full((2, 2), 2.0, dtype=np.float32)
        for direction in directions
    }

    output_dir = tmp_path / "face_diagnostics"
    output_dir.mkdir()
    marker = output_dir / "preserve.txt"
    marker.write_text("keep this", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        reconstruction_diagnostics.save_face_diagnostics(
            views, depths, depths, output_dir
        )

    assert marker.read_text(encoding="utf-8") == "keep this"
