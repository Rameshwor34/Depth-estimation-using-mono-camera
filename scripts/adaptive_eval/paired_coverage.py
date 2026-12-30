"""Validate paired coverage results against the full 19-pose camera schedule."""
import argparse
import csv
from pathlib import Path


def offsets():
    yield (0., 0., 0.)
    for distance in (.1, .25, .5):
        for axis in range(3):
            for sign in (-1, 1):
                yield tuple(distance * sign if k == axis else 0. for k in range(3))


def compare(rows):
    groups = {}
    expected = set(offsets())
    for row in rows:
        scene, mode = row["scene"], row["mode"]
        pose = tuple(float(row[f"{axis}_offset_m"]) for axis in "xyz")
        if mode not in ("detail", "fine") or pose not in expected:
            raise ValueError(f"Unexpected mode or offset in {scene}")
        group = groups.setdefault((scene, mode), {})
        if pose in group:
            raise ValueError(f"Duplicate pose in {scene} {mode}")
        rays = int(row["rays"])
        observed = int(row["missed_observed"])
        combined = int(row["missed_combined"])
        if rays != 6 * 512**2 or not 0 <= combined <= observed <= rays:
            raise ValueError(f"Invalid ray counts in {scene} {mode}")
        hit = row["first_observed_hit_m"]
        crossing = bool(hit) and float(hit) <= max(map(abs, pose))
        group[pose] = (observed, combined, crossing)

    if not groups:
        raise ValueError("No coverage rows")
    for scene in sorted({key[0] for key in groups}):
        for mode in ("detail", "fine"):
            poses = groups.get((scene, mode), {})
            if set(poses) != expected:
                raise ValueError(f"Incomplete pose set in {scene} {mode}")
            observed, combined, crossings = zip(*poses.values())
            yield dict(scene=scene, mode=mode, positions=len(poses),
                       fully_covered=combined.count(0), missed_observed=sum(observed),
                       missed_combined=sum(combined), crossings=sum(crossings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    with args.coverage.open(encoding="utf-8-sig") as f:
        results = list(compare(csv.DictReader(f)))
    with args.summary.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
