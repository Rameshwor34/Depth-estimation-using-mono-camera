"""Cross-check viewer stops against independent two-sided mesh intersections."""
import argparse
import csv
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys

from .coverage import main as coverage


def verify(rows, stops):
    seen = set()
    for row in rows:
        offset = [float(row[k + "_offset_m"]) for k in "xyz"]
        if not any(offset):
            continue
        axis = next(i for i, value in enumerate(offset) if value)
        label = ("+" if offset[axis] > 0 else "-") + "XYZ"[axis]
        key = (row["scene"], row["mode"], label)
        stop = stops[key]
        hit = row["first_observed_hit_m"]
        if not 0 < stop <= 10:
            raise ValueError(f"Invalid camera stop for {key}")
        if hit and stop > float(hit) - .02 + 1e-5:
            raise ValueError(f"Camera exceeded clearance for {key}: {stop} vs {hit}")
        if key not in seen:
            seen.add(key)
            yield [*key, hit, stop, float(hit) - stop if hit else ""]
    if seen != set(stops):
        raise ValueError("Coverage and viewer inputs differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    glbs = sorted(args.root.glob("*/*_high.glb"))
    if not glbs:
        parser.error("No High exports")
    test = Path(__file__).with_name("test_collision.mjs")
    result = subprocess.run(["node", test, "--csv", *glbs], check=True, capture_output=True, text=True)
    stops = {(r["scene"], r["mode"], r["axis"]): float(r["stop_distance"])
             for r in csv.DictReader(StringIO(result.stdout))}
    if len(stops) != len(glbs) * 6:
        raise ValueError("Expected six distinct stops per GLB")
    out = StringIO()
    with redirect_stdout(out):
        coverage(args.root, [.1])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["scene", "mode", "axis", "first_observed_hit", "stop", "clearance"])
    writer.writerows(verify(csv.DictReader(StringIO(out.getvalue())), stops))


if __name__ == "__main__":
    main()
