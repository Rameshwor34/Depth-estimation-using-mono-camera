import numpy as np
import pytest

pytest.importorskip("moderngl")
from scripts.adaptive_eval.coverage import axis_clearance, camera_offsets


def test_offsets_cover_both_signs_and_center_once():
    poses = list(camera_offsets([.1, .25]))
    assert poses[0] == (0, 0, 0)
    assert len(set(poses)) == len(poses) == 13
    for pose in poses[1:]:
        assert np.count_nonzero(pose) == 1
        assert tuple(-x for x in pose) in poses


@pytest.mark.parametrize("axis", range(3))
def test_first_observed_hit(axis):
    face = np.array([[2., -1., -1.], [2., 1., -1.], [2., 0., 1.]])
    mesh = np.stack([face * 2, face[::-1], -face / 2, face * 0, face + [-1, 3, 0]])
    hits = axis_clearance(np.roll(mesh, axis, axis=2))
    assert hits[axis, 1] == 2
    assert hits[axis, -1] == 1
    assert np.isinf(hits[(axis + 1) % 3, 1])


def test_camera_verification_rejects_crossing_and_reports_unknown():
    from scripts.adaptive_eval.check_collision import verify

    row = dict(scene="room", mode="hybrid", x_offset_m=".1", y_offset_m="0",
               z_offset_m="0", first_observed_hit_m=".24")
    key = ("room", "hybrid", "+X")
    assert list(verify([row], {key: .22}))[0][-1] == pytest.approx(.02)
    with pytest.raises(ValueError, match="exceeded clearance"):
        list(verify([row], {key: .25}))
    row["first_observed_hit_m"] = ""
    assert list(verify([row], {key: 10}))[0][-1] == ""
