"""Deterministic replay of reconstruct_room_surfaces on saved real inputs.

REPLAY_MODE=snapshot : run RUNS times, record the baseline, flag nondeterministic outputs
REPLAY_MODE=compare  : run, then diff every output against the baseline bit for bit

Env: REPLAY_FIXTURE (/tmp/replay_fixture), REPLAY_BASELINE (/tmp/replay_baseline.pkl),
     MESH_STRIDE (3), PREVIEW_STRIDE (6), REPLAY_RUNS (2)

Detections are not part of the saved fixture, so the replay passes None.
"""

import dataclasses
import hashlib
import os
import pickle
import sys
import time

import numpy as np
from PIL import Image

FIXTURE = os.getenv("REPLAY_FIXTURE", "/tmp/replay_fixture")
BASELINE = os.getenv("REPLAY_BASELINE", "/tmp/replay_baseline.pkl")
MESH_STRIDE = int(os.getenv("MESH_STRIDE", "3"))
PREVIEW_STRIDE = int(os.getenv("PREVIEW_STRIDE", "6"))
RUNS = max(2, int(os.getenv("REPLAY_RUNS", "2")))
DIRECTIONS = ("front", "right", "back", "left", "up", "down")


def load_inputs():
    views, depths = {}, {}
    for direction in DIRECTIONS:
        with Image.open(f"{FIXTURE}/{direction}_rgb.png") as image:
            views[direction] = image.convert("RGB")
        depths[direction] = np.load(f"{FIXTURE}/{direction}_depth_used_m.npy").astype(
            np.float32, copy=False
        )
    return views, depths


def leaves(value, path="result"):
    """Flatten a result into {path: comparable leaf}; files are replaced by their hash."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from leaves(value[key], f"{path}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from leaves(item, f"{path}[{index}]")
    elif isinstance(value, Image.Image):
        yield path, np.asarray(value).copy()
    elif isinstance(value, np.ndarray):
        yield path, value.copy()
    elif isinstance(value, np.generic):
        yield path, np.asarray(value)
    elif isinstance(value, (bytes, bytearray)):
        yield path, np.frombuffer(bytes(value), dtype=np.uint8).copy()
    elif isinstance(value, str) and len(value) < 1024 and os.path.isfile(value):
        with open(value, "rb") as handle:
            data = handle.read()
        yield path, ("file", hashlib.sha256(data).hexdigest(), len(data))
    else:
        yield path, value


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return False
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001
        return False


def describe(a, b):
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return f"{a.dtype}{a.shape} vs {b.dtype}{b.shape}"
        if a.dtype.kind in "fc":
            equal = (a == b) | (np.isnan(a) & np.isnan(b))
            diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
            worst = float(np.max(diff[~equal])) if (~equal).any() else 0.0
            return f"{int((~equal).sum()):,} of {a.size:,} elements differ, max |diff| {worst:.3g}"
        return f"{int(np.count_nonzero(a != b)):,} of {a.size:,} elements differ"
    return f"{str(a)[:70]!r} vs {str(b)[:70]!r}"


def run_once(fn):
    views, depths = load_inputs()
    start = time.perf_counter()
    result = fn(views, depths, None, mesh_stride=MESH_STRIDE, preview_stride=PREVIEW_STRIDE)
    elapsed = time.perf_counter() - start
    return dict(leaves(result)), elapsed


def brief(leaf):
    if isinstance(leaf, np.ndarray):
        return f"ndarray{leaf.shape} {leaf.dtype}"
    return repr(leaf)[:70]


def main():
    if not os.path.isdir(FIXTURE):
        sys.exit(f"fixture not found at {FIXTURE}: docker cp .\\replay_fixture into the container first")
    mode = os.getenv("REPLAY_MODE", "compare")
    from app.vision.reconstruction import reconstruct_room_surfaces

    runs = [run_once(reconstruct_room_surfaces) for _ in range(RUNS)]
    best = min(elapsed for _, elapsed in runs)
    first = runs[0][0]
    print(f"mode={mode} mesh_stride={MESH_STRIDE} preview_stride={PREVIEW_STRIDE} "
          f"| reconstruct_room_surfaces best of {RUNS}: {best:.2f}s | {len(first)} output leaves")

    if mode == "snapshot":
        flaky = sorted(
            {p for p in first if not same(first[p], runs[1][0].get(p))}
            | (set(runs[1][0]) - set(first))
        )
        with open(BASELINE, "wb") as handle:
            pickle.dump({"leaves": first, "flaky": flaky, "seconds": best}, handle, protocol=4)
        print(f"baseline written to {BASELINE} ({os.path.getsize(BASELINE) / 1e6:.0f} MB)")
        print(f"nondeterministic leaves (ignored by compare): {len(flaky)}")
        for path in flaky[:10]:
            print(f"  {path}")
        print("\noutput schema:")
        for path, leaf in list(first.items())[:40]:
            print(f"  {path}: {brief(leaf)}")
        if len(first) > 40:
            print(f"  ... {len(first) - 40} more")
        return

    with open(BASELINE, "rb") as handle:
        baseline = pickle.load(handle)
    ignored = set(baseline["flaky"])
    expected = baseline["leaves"]
    problems = []
    for path in sorted(set(expected) | set(first)):
        if path in ignored:
            continue
        if path not in first:
            problems.append(f"missing now: {path}")
        elif path not in expected:
            problems.append(f"new output: {path}")
        elif not same(expected[path], first[path]):
            problems.append(f"DIFF {path}: {describe(expected[path], first[path])}")
    compared = len(set(expected) | set(first)) - len(ignored)
    print(f"compared {compared} leaves | ignored {len(ignored)} nondeterministic | mismatches={len(problems)}")
    for line in problems[:25]:
        print(f"  {line}")
    print(f"baseline {baseline['seconds']:.2f}s -> now {best:.2f}s "
          f"({baseline['seconds'] / best:.2f}x)")
    if problems:
        sys.exit(1)


main()