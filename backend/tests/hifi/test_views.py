import numpy as np

from app.hifi.projection import View, cube_view
from app.hifi.sphere import detect_coverage, erp_grid, lonlat_to_dirs
from app.hifi.views import DET_FOV, _nms, _to_face, analyse_faces, face_depth_from_fused


def test_nms_suppresses_overlaps_and_slice_fragments():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [10, 10, 40, 40], [200, 200, 260, 260]], float)
    scores = np.array([0.9, 0.8, 0.5, 0.7]); classes = np.array([1, 1, 1, 1])
    keep = _nms(boxes, scores, classes)
    assert keep.tolist() == [0, 3]


def test_box_maps_from_wide_view_to_face():
    face = cube_view("front", 512)
    det = View(face.forward, face.right, face.up, DET_FOV, 610)
    centre = 610 / 2
    b, frac = _to_face(np.array([[centre - 20, centre - 20, centre + 20, centre + 20]]), det, face)
    assert frac[0] == 1.0
    assert abs((b[0, 0] + b[0, 2]) / 2 - 256) < 2


def test_face_depths_agree_at_shared_edges():
    cov = detect_coverage(512, 256)
    lon, lat = erp_grid(1024, 512)
    d = lonlat_to_dirs(lon, lat)
    with np.errstate(divide="ignore"):
        t = np.abs(np.array([3.0, 1.4, 4.0]) / d)
    r = np.min(np.where(np.isfinite(t), t, np.inf), -1)
    front = face_depth_from_fused(r, cov, cube_view("front", 256))
    right = face_depth_from_fused(r, cov, cube_view("right", 256))
    # planar depth of the same rays seen from two faces of a 90° cube is equal at their shared edge
    rel = np.abs(front[:, -1] / right[:, 0] - 1)
    assert np.median(rel) < 0.01


def test_analyse_faces_without_detector_returns_six_faces():
    cov = detect_coverage(512, 256)
    rgb = np.full((256, 512, 3), 128, np.uint8)
    faces = analyse_faces(rgb, cov, np.full((256, 512), 3.0), model=None, face_size=64)
    assert [f.direction for f in faces] == ["front", "right", "back", "left", "up", "down"]
    assert all(f.image.shape == (64, 64, 3) and f.min_depth_m > 0 for f in faces)


def test_to_face_with_no_boxes_keeps_shape():
    face = cube_view("front", 64)
    det = View(face.forward, face.right, face.up, DET_FOV, 76)
    b, frac = _to_face(np.zeros((0, 4)), det, face)
    assert b.shape == (0, 4) and frac.shape == (0,)


def test_detect_faces_with_fake_detector_merges_and_maps_boxes():
    from app.hifi.views import detect_faces

    class Boxes:
        def __init__(self, xyxy, conf, cls):
            import types
            self.xyxy = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: xyxy))
            self.conf = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: conf))
            self.cls = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: cls))
            self._n = len(xyxy)

        def __len__(self):
            return self._n

    class Result:
        names = {0: "chair"}

        def __init__(self, shape):
            h, w = shape[:2]
            self.boxes = Boxes(np.array([[w * 0.4, h * 0.4, w * 0.6, h * 0.6]]), np.array([0.9]), np.array([0.0]))

    fake = lambda img, **kw: [Result(img.shape)]  # noqa: E731
    cov = detect_coverage(512, 256)
    faces = detect_faces(np.full((256, 512, 3), 128, np.uint8), cov, fake, face_size=64)
    assert all(len(f["detections"]) == 1 and f["detections"][0]["label"] == "chair" for f in faces)
