"""Pre-optimization morphology._flat_filter, kept as an exactness oracle."""
from __future__ import annotations

import numpy as np


def flat_filter_reference(
    source: np.ndarray,
    half_widths: tuple[int, ...],
    ufunc: np.ufunc,
    identity: np.float32,
) -> np.ndarray:
    height, width = source.shape
    anchor_y = len(half_widths) // 2
    pad_x = max(half_widths)
    padded = np.full((height + 2 * anchor_y, width + 2 * pad_x), identity, dtype=np.float32)
    padded[anchor_y : anchor_y + height, pad_x : pad_x + width] = source

    tables = [padded]
    span = 1
    while span * 2 <= 2 * pad_x + 1:
        previous = tables[-1]
        tables.append(ufunc(previous[:, :-span], previous[:, span:]))
        span *= 2

    rows_by_half: dict[int, list[int]] = {}
    for offset, half in enumerate(half_widths):
        if half >= 0:
            rows_by_half.setdefault(half, []).append(offset)

    result = np.full((height, width), identity, dtype=np.float32)
    for half, offsets in rows_by_half.items():
        length = 2 * half + 1
        level = length.bit_length() - 1
        start = pad_x - half
        table = tables[level]
        if length == 1:
            window = table[:, start : start + width]
        else:
            tail = start + length - (1 << level)
            window = ufunc(table[:, start : start + width], table[:, tail : tail + width])
        for offset in offsets:
            ufunc(result, window[offset : offset + height], out=result)
    return result