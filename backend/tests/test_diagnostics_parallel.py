"""Threaded save_face_diagnostics must write byte-identical files; map_ordered must drain."""

import hashlib
import pathlib
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path.cwd() / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from app.vision import parallel
from app.vision import reconstruction_diagnostics as diagnostics
from _diagnostics_reference import save_face_diagnostics_reference
from _scenes import room_scene


def tree(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.iterdir())}


def make_inputs():
    views, used = room_scene(64, 64, seed=3, holes=False, far_patch=False)
    raw = {direction: (depth * 3.0).astype(np.float32) for direction, depth in used.items()}
    return views, raw, used


def test_files_and_summary_match_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    views, raw, used = make_inputs()
    expected = save_face_diagnostics_reference(views, raw, used, tmp_path / "ref", stride=3)
    actual = diagnostics.save_face_diagnostics(views, raw, used, tmp_path / "new", stride=3)

    assert tree(tmp_path / "ref") == tree(tmp_path / "new")
    assert expected["faces"] == actual["faces"]
    assert list(expected["faces"]) == list(actual["faces"])
    assert actual["directory"] == str(tmp_path / "new")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new", "ref"]  # no temp leftovers


def test_failure_leaves_nothing_behind_and_publishes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    views, raw, used = make_inputs()
    real_save_ply = diagnostics.save_ply

    def flaky_save_ply(points, colors, output_path, *args, **kwargs):
        if "down_point_cloud" in str(output_path):
            raise RuntimeError("disk full")
        return real_save_ply(points, colors, output_path, *args, **kwargs)

    monkeypatch.setattr(diagnostics, "save_ply", flaky_save_ply)
    with pytest.raises(RuntimeError, match="disk full"):
        diagnostics.save_face_diagnostics(views, raw, used, tmp_path / "out", stride=3)
    assert list(tmp_path.iterdir()) == []


def test_existing_output_dir_and_missing_faces_are_rejected(tmp_path):
    views, raw, used = make_inputs()
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        diagnostics.save_face_diagnostics(views, raw, used, tmp_path / "out")
    partial = {k: v for k, v in views.items() if k != "up"}
    with pytest.raises(ValueError, match="all six"):
        diagnostics.save_face_diagnostics(partial, raw, used, tmp_path / "fresh")


def test_map_ordered_finishes_every_task_before_raising(monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)
    finished = []

    def work(index):
        if index == 0:
            raise RuntimeError("first")
        time.sleep(0.2)
        finished.append(index)
        return index

    with pytest.raises(RuntimeError, match="first"):
        parallel.map_ordered(work, range(4))
    assert sorted(finished) == [1, 2, 3]


def test_map_ordered_raises_the_first_error_in_input_order(monkeypatch):
    monkeypatch.setattr(parallel, "_worker_count", lambda: 4)

    def work(index):
        if index == 1:
            time.sleep(0.15)
            raise ValueError("early index, slow")
        if index == 3:
            raise KeyError("late index, fast")
        return index

    with pytest.raises(ValueError, match="early index, slow"):
        parallel.map_ordered(work, range(4))