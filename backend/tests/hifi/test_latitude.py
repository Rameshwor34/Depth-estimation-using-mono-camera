import numpy as np
import pytest

from scripts.adaptive_eval.latitude import bands


def test_global_alignment_and_common_mask():
    gt = np.ones((6, 4), np.float32)
    a = 2 * gt
    a[0] = 4
    b = gt.copy()
    b[-1, 0] = np.nan
    rows = list(bands(gt, {"a": a, "b": b}))
    assert len(rows) == 12
    assert rows[0][2] == rows[6][2] == 3
    assert sum(row[3] for row in rows[:6]) == pytest.approx(1)
    assert rows[5][1] == 60
    assert rows[5][-1] == pytest.approx(1)
    assert all(row[-1] == 0 for row in rows[6:])


def test_missing_common_support():
    gt = np.ones((6, 4), np.float32)
    with pytest.raises(ValueError, match="common valid"):
        list(bands(gt, {"bad": -gt}))
