"""Compare ZIP compression levels without changing any archived array bytes.

Run from the repository root:

    python backend/tests/bench_diagnostics_compression.py <face-diagnostics-dir>

The benchmark writes archives to memory so it measures ZIP compression rather
than filesystem latency. It alternates levels across repeated runs and verifies
each decompressed member against the original NPY/JSON bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import statistics
import time
import zipfile
from pathlib import Path

DIRECTIONS = ("front", "right", "back", "left", "up", "down")
CONFIGS = (
    ("deflate-1", zipfile.ZIP_DEFLATED, 1),
    ("deflate-6", zipfile.ZIP_DEFLATED, 6),
    ("stored", zipfile.ZIP_STORED, None),
)


def benchmark(diagnostic_dir: Path, repeats: int = 7) -> None:
    members = {
        f"{direction}_depth_{suffix}_m.npy": diagnostic_dir
        / f"{direction}_depth_{suffix}_m.npy"
        for direction in DIRECTIONS
        for suffix in ("raw", "used")
    }
    members["manifest.json"] = diagnostic_dir / "summary.json"
    missing = [str(path) for path in members.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required diagnostic files are missing: " + ", ".join(missing))

    expected = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in members.items()
    }
    times = {name: [] for name, _, _ in CONFIGS}
    sizes = {name: [] for name, _, _ in CONFIGS}

    for repeat in range(repeats):
        order = CONFIGS[repeat % len(CONFIGS) :] + CONFIGS[: repeat % len(CONFIGS)]
        for name, method, level in order:
            buffer = io.BytesIO()
            started = time.perf_counter()
            with zipfile.ZipFile(
                buffer,
                "w",
                compression=method,
                compresslevel=level,
            ) as archive:
                for member_name, source in members.items():
                    archive.write(source, arcname=member_name)
            times[name].append(time.perf_counter() - started)
            archive_bytes = buffer.getvalue()
            sizes[name].append(len(archive_bytes))
            with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
                if set(archive.namelist()) != set(members):
                    raise AssertionError(f"Unexpected archive members at {name}")
                for member_name, digest in expected.items():
                    actual = hashlib.sha256(archive.read(member_name)).hexdigest()
                    if actual != digest:
                        raise AssertionError(f"Archived bytes changed: {member_name}")

    print(f"fixture={diagnostic_dir.resolve()} | members={len(members)} | repeats={repeats}")
    for name, _, _ in CONFIGS:
        values = times[name]
        print(
            f"{name}: median={statistics.median(values):.3f}s "
            f"min={min(values):.3f}s max={max(values):.3f}s "
            f"size={statistics.median(sizes[name])/1e6:.3f}MB "
            f"runs={','.join(f'{value:.3f}' for value in values)} exact=True"
        )
    level_1 = statistics.median(times["deflate-1"])
    level_6 = statistics.median(times["deflate-6"])
    size_1 = statistics.median(sizes["deflate-1"])
    size_6 = statistics.median(sizes["deflate-6"])
    print(
        f"deflate-1 vs deflate-6: speedup={level_6/level_1:.2f}x "
        f"runtime_reduction={(level_6-level_1)/level_6*100:.1f}% "
        f"size_change={(size_1-size_6)/size_6*100:+.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic_dir", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("--repeats must be at least 3")
    benchmark(args.diagnostic_dir, args.repeats)
