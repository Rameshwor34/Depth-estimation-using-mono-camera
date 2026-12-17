"""Six-view geometry pinned against analytic scenes (Duet directive 5A)."""
import numpy as np
import pytest

from app.hifi.projection import CUBE_BASES, cube_view
from app.hifi.six_view_check import (
    CUBE_ADJACENCY, BoxRoom, CylinderRoom, SphereRoom, erp_round_trip_error, face_depths, handedness,
    pair_disagreement, shared_edge_dirs, summarize,
)
from app.hifi.sphere import planar_to_radial

SCENES = [BoxRoom(), SphereRoom(), CylinderRoom()]


def test_every_face_uses_the_same_handed_frame():
    assert handedness() == pytest.approx({name: 1.0 for name in CUBE_BASES})
    for f, r, u in CUBE_BASES.values():
        basis = np.array([f, r, u], float)
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)


def test_adjacency_is_the_twelve_cube_edges():
    pairs = {frozenset(p) for p in CUBE_ADJACENCY}
    assert len(pairs) == 12
    for name in CUBE_BASES:
        assert sum(name in p for p in pairs) == 4  # every face borders four others
    for a, b in (("front", "back"), ("left", "right"), ("up", "down")):
        assert frozenset((a, b)) not in pairs
        with pytest.raises(ValueError):
            shared_edge_dirs(a, b)


def test_shared_edge_directions_land_on_both_face_borders():
    size = 64
    for a, b in CUBE_ADJACENCY:
        d = shared_edge_dirs(a, b, 32)
        for name in (a, b):
            px, py, front = cube_view(name, size).project(d)
            assert front.all()
            edge = np.minimum.reduce([np.abs(px + 0.5), np.abs(px - size + 0.5),
                                      np.abs(py + 0.5), np.abs(py - size + 0.5)])
            assert edge.max() < 1e-9  # exactly on the outer pixel boundary


def test_pixel_centre_rays_are_symmetric():
    rays = cube_view("front", 8).rays()
    np.testing.assert_allclose(rays[:, :, 0], -rays[:, ::-1, 0], atol=1e-12)
    np.testing.assert_allclose(rays[:, :, 1], -rays[::-1, :, 1], atol=1e-12)
    assert rays[0, 0, 1] > 0 and rays[0, 0, 0] < 0  # row 0 is up, column 0 is left


@pytest.mark.parametrize("scene", SCENES, ids=lambda s: type(s).__name__)
def test_exact_depths_agree_on_all_twelve_edges(scene):
    rep = pair_disagreement(face_depths(scene, 96))
    s = summarize(rep)
    assert s["pairs"] == 12 and s["min_coverage"] == 1.0
    # bilinear sampling at the outer pixel boundary only extrapolates half a pixel
    assert s["worst_median"] < 2e-3
    assert s["worst_p95"] < 1e-2


def test_planar_z_must_be_converted_before_comparison():
    """Comparing raw planar z across faces is wrong away from the face centre (H6)."""
    depths = face_depths(BoxRoom(), 96)
    radial = {k: planar_to_radial(v, 90.0) for k, v in depths.items()}
    # centre pixel: planar == radial; corner: radial = z * sqrt(1 + 2 t^2) with t ~ 1
    c = 48
    assert radial["front"][c, c] == pytest.approx(depths["front"][c, c], rel=1e-3)
    assert radial["front"][0, 0] / depths["front"][0, 0] == pytest.approx(np.sqrt(3), rel=0.03)


SCALE = {"front": 1.25, "right": 0.8, "back": 1.1, "left": 0.9, "up": 1.3, "down": 0.75}


def _aligned(depths, **kw):
    from app.vision.pointcloud import align_depth_maps

    aligned, _ = align_depth_maps({k: v.astype(np.float32) for k, v in depths.items()}, **kw)
    return {k: np.asarray(v, float) for k, v in aligned.items()}


def test_injected_scale_is_detected_then_reduced_by_edge_alignment():
    bad = face_depths(BoxRoom(), 96, scale=SCALE, noise=0.005, seed=1)
    before = summarize(pair_disagreement(bad))
    assert before["worst_median"] > 0.2
    after = summarize(pair_disagreement(_aligned(bad)))
    assert after["worst_median"] < before["worst_median"] / 4
    assert after["min_coverage"] == 1.0


@pytest.mark.xfail(strict=True, reason="known gap (DECISIONS.md 25): the legacy edge aligner's default "
                   "tilt damping leaves ~5.5% median disagreement on down-face edges for pure per-face "
                   "scale errors with zero noise; target is <= 2%")
def test_legacy_edge_alignment_meets_two_percent_target():
    bad = face_depths(BoxRoom(), 96, scale=SCALE)
    assert summarize(pair_disagreement(_aligned(bad)))["worst_median"] <= 0.02


def test_stronger_tilt_damping_closes_most_of_the_gap():
    bad = face_depths(BoxRoom(), 96, scale=SCALE)
    default = summarize(pair_disagreement(_aligned(bad)))["worst_median"]
    damped = summarize(pair_disagreement(_aligned(bad, stride=1, gradient_damping=100.0)))["worst_median"]
    assert damped < default / 3


def test_masking_is_reported_as_coverage():
    depths = face_depths(BoxRoom(), 64)
    valid = {k: np.ones_like(v, bool) for k, v in depths.items()}
    valid["front"][:, -2:] = False  # reject the front face's right border
    rep = pair_disagreement(depths, valid=valid)
    assert rep["front-right"]["coverage"] == 0.0 and rep["front-right"]["median"] is None
    assert rep["right-back"]["coverage"] == 1.0


def test_erp_cube_erp_round_trip_is_sub_pixel():
    err = erp_round_trip_error(width=512, face=256)
    assert err["coverage"] == 1.0
    assert err["mean_px"] < 0.1
    assert err["p95_px"] < 0.3
