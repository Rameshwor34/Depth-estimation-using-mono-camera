"""Exact large-kernel morphological opening for flat, row-run structuring elements.

cv2.morphologyEx costs O(kernel area) per pixel (~8k operations per pixel for a
101x101 disk). A disk is a union of horizontal runs centered on the anchor, so
erode/dilate decompose into one windowed min/max per distinct run width (a sparse
table makes each O(1) per pixel) plus one shifted ufunc per kernel row.

Only min/max are used, so the result is bit-identical to OpenCV's for float32
input without NaNs. Anything else falls back to cv2.morphologyEx unchanged.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

# Below this kernel height OpenCV's own implementation is already fast.
MIN_KERNEL_HEIGHT = 15


@lru_cache(maxsize=16)
def _row_half_widths(mask_bytes: bytes, height: int, width: int) -> tuple[int, ...] | None:
    """Per-row run half-widths (-1 for an empty row), or None if not decomposable.

    Requires odd dimensions, every row a single run centered on the anchor, and
    180-degree symmetry (so erode/dilate need no kernel reflection).
    """
    if height % 2 == 0 or width % 2 == 0:
        return None
    mask = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(height, width)
    anchor_x = width // 2
    half_widths: list[int] = []
    for row in mask:
        columns = np.flatnonzero(row)
        if len(columns) == 0:
            half_widths.append(-1)
            continue
        half = anchor_x - int(columns[0])
        if half < 0 or len(columns) != 2 * half + 1 or int(columns[-1]) != anchor_x + half:
            return None
        half_widths.append(half)
    if max(half_widths) < 0 or half_widths != half_widths[::-1]:
        return None
    return tuple(half_widths)


def _flat_filter(
    source: np.ndarray,
    half_widths: tuple[int, ...],
    ufunc: np.ufunc,
    identity: np.float32,
) -> np.ndarray:
    """Erode (np.minimum, +inf) or dilate (np.maximum, -inf) with the run kernel.

    Out-of-image pixels are ignored, exactly like OpenCV's default border value.
    """
    height, width = source.shape
    anchor_y = len(half_widths) // 2
    pad_x = max(half_widths)
    padded = np.full((height + 2 * anchor_y, width + 2 * pad_x), identity, dtype=np.float32)
    padded[anchor_y : anchor_y + height, pad_x : pad_x + width] = source

    # Sparse table over columns: tables[k][:, j] = op(padded[:, j : j + 2**k]).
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
    window_buffer = np.empty((padded.shape[0], width), dtype=np.float32)  # reused for every row width
    for half, offsets in rows_by_half.items():
        length = 2 * half + 1
        level = length.bit_length() - 1
        start = pad_x - half
        table = tables[level]
        if length == 1:
            window = table[:, start : start + width]
        else:
            tail = start + length - (1 << level)
            window = ufunc(table[:, start : start + width], table[:, tail : tail + width], out=window_buffer)
        for offset in offsets:
            ufunc(result, window[offset : offset + height], out=result)
    return result


def morph_open(source: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Drop-in for cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel) (default borders)."""
    if (
        source.ndim != 2
        or source.dtype != np.float32
        or kernel.ndim != 2
        or kernel.shape[0] < MIN_KERNEL_HEIGHT
        or np.isnan(source).any()
    ):
        return cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel)

    mask = np.ascontiguousarray(kernel != 0, dtype=np.uint8)
    half_widths = _row_half_widths(mask.tobytes(), mask.shape[0], mask.shape[1])
    if half_widths is None:
        return cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel)

    eroded = _flat_filter(source, half_widths, np.minimum, np.float32(np.inf))
    return _flat_filter(eroded, half_widths, np.maximum, np.float32(-np.inf))