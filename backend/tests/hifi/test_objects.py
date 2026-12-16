import numpy as np

from app.hifi.objects import background_layer, nadir_mask, refine_objects
from app.hifi.sphere import detect_coverage, erp_grid


def test_background_layer_covers_object_and_lies_behind_it():
    cov = detect_coverage(512, 256)
    lon, lat = erp_grid(256, 128)
    r = np.full((128, 256), 4.0)
    obj = (np.abs(lon) < 0.15) & (np.abs(lat + 0.2) < 0.15)
    r[obj] = 2.0
    rgb = np.full((256, 512, 3), 100, np.uint8)
    r_bg, tex, info = background_layer(r, rgb, cov, reach_px=8)
    assert info["layer_pixels"] > 0.5 * obj.sum()
    inside = obj & np.isfinite(r_bg)
    assert np.allclose(r_bg[inside], 4.0, rtol=0.02)       # surface continued behind the object
    assert not np.isfinite(r_bg[~obj & (np.abs(lon) > 1)]).any()


def test_nadir_tripod_is_detected_and_inpainted():
    cov = detect_coverage(1024, 512)
    lon, lat = erp_grid(1024, 512)
    rgb = np.full((512, 1024, 3), 170, np.uint8)
    rgb[(np.sin(lon * 40) > 0) & (lat < -0.6)] = 140      # textured floor
    rgb[lat < -np.radians(84)] = 10                       # dark tripod patch
    out, info = nadir_mask(rgb, cov)
    assert info["nadir"] == "inpainted"
    assert out[lat < -np.radians(88)].mean() > 100


def test_object_refinement_rejects_inconsistent_crops():
    cov = detect_coverage(512, 256)
    q = np.full((128, 256), 0.25)
    rgb = np.full((256, 512, 3), 90, np.uint8)
    wild = lambda fov: (lambda img: np.random.default_rng(0).uniform(0.5, 9, img.shape[:2]))  # noqa: E731
    out, info = refine_objects(q, rgb, cov, wild, [{"label": "chair", "confidence": 0.9, "lon": 0, "lat": -10, "size_deg": 20}], size=64)
    assert info["objects_refined"] == 0 and np.allclose(out, q)
