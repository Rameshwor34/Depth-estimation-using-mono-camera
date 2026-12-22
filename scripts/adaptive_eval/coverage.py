"""Rasterize DepthRoom GLBs from six directions including both poles (requires moderngl)."""
import argparse
import csv
from pathlib import Path
import struct
import sys

import moderngl
import numpy as np

from app.hifi.glb import read_glb_json


def camera_offsets(distances):
    yield (0., 0., 0.)
    for distance in distances:
        for axis in range(3):
            for sign in (1, -1):
                yield tuple(sign * distance if k == axis else 0. for k in range(3))


def axis_clearance(triangles):
    """Nearest two-sided observed intersection on each signed coordinate axis."""
    limits = {}
    for axis in range(3):
        # Barycentric weights of the origin in the orthogonal projection.
        u, v = (triangles[:, :, (axis + k) % 3].astype(np.float64) for k in (1, 2))
        a, b, c = u.T
        d, e, f = v.T
        weights = np.column_stack((b*f - c*e, c*d - a*f, a*e - b*d))
        det = weights.sum(axis=1)
        hit = (det != 0) & ((weights >= 0).all(axis=1) | (weights <= 0).all(axis=1))
        coord = (weights[hit] * triangles[hit, :, axis]).sum(axis=1) / det[hit]
        for sign in (1, -1):
            distance = sign * coord
            limits[axis, sign] = distance[distance > 0].min(initial=np.inf)
    return limits


def measure(ctx, program, frame, path, offsets, check_clearance=False):
    doc = read_glb_json(path)
    blob = path.read_bytes()
    start = 28 + struct.unpack_from("<I", blob, 12)[0]

    def data(idx, expected):
        acc = doc["accessors"][idx]
        assert acc["componentType"] == expected
        view = doc["bufferViews"][acc["bufferView"]]
        i = start + view.get("byteOffset", 0)
        return memoryview(blob)[i:i + view["byteLength"]]

    resources = []
    batches = []
    limits = {}
    try:
        for node in doc["nodes"]:
            if set(node).intersection({"matrix", "rotation", "translation", "scale"}):
                raise ValueError("Only untransformed DepthRoom nodes are supported")
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                positions = data(prim["attributes"]["POSITION"], 5126)
                indices = data(prim["indices"], 5125)
                if check_clearance and node["name"] == "observed":
                    points = np.frombuffer(positions, "<f4").reshape(-1, 3)
                    faces = np.frombuffer(indices, "<u4").reshape(-1, 3)
                    for key, dist in axis_clearance(points[faces]).items():
                        limits[key] = min(limits.get(key, np.inf), dist)
                v = ctx.buffer(positions)
                i = ctx.buffer(indices)
                vao = ctx.vertex_array(program, [(v, "3f", "pos")], i)
                resources.extend([vao, v, i])
                batches.append((node["name"], vao))
        for shift in offsets:
            program["shift"].value = shift
            missed = [0, 0]
            for axis in range(3):
                program["axis"].value = axis
                for sign in (-1., 1.):
                    program["side"].value = sign
                    frame.clear()
                    for idx, layer in enumerate(("observed", "inpainted")):
                        for name, vao in batches:
                            if name == layer:
                                vao.render()
                        missed[idx] += frame.read(components=1, alignment=1).count(b"\x00")
            row = [path.parent.name, path.stem.split("_")[0], *shift,
                   6 * frame.width * frame.height, *missed]
            if check_clearance:
                axis = int(np.argmax(np.abs(shift)))
                limit = limits.get((axis, np.sign(shift[axis])), np.inf)
                row.append(round(float(limit), 7) if np.isfinite(limit) else "")
            yield row
    finally:
        for resource in resources:
            resource.release()


def main(root, distances=None):
    paths = sorted(root.glob("*/*_high.glb"))
    if not paths:
        raise ValueError(f"No DepthRoom exports found under {root}")
    if distances is None:
        offsets = [(0, 0, 0), (.1, 0, 0)]
    else:
        if not all(np.isfinite(d) and d > 0 for d in distances):
            raise ValueError("Distances must be finite and positive")
        offsets = list(camera_offsets(dict.fromkeys(distances)))
    ctx = moderngl.create_standalone_context()
    frame = ctx.simple_framebuffer((512, 512), components=1)
    frame.use()
    program = ctx.program(vertex_shader="""#version 330
        in vec3 pos;
        uniform int axis;
        uniform float side;
        uniform vec3 shift;
        void main() {
            vec3 p = pos - shift;
            gl_Position = vec4(p[(axis+1)%3], p[(axis+2)%3], 0.001, side*p[axis]);
        }""", fragment_shader="""#version 330
        out vec4 color;
        void main() { color = vec4(1.); }""")
    out = csv.writer(sys.stdout, lineterminator="\n")
    axes = ["x_offset_m"]
    if distances is not None:
        axes.extend(["y_offset_m", "z_offset_m"])
    header = ["scene", "mode", *axes, "rays", "missed_observed", "missed_combined"]
    if distances is not None:
        header.append("first_observed_hit_m")
    out.writerow(header)
    for path in paths:
        for row in measure(ctx, program, frame, path, offsets, distances is not None):
            if distances is None:
                del row[3:5]  # Preserve the original two-pose CSV schema.
            out.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--distances", nargs="+", type=float,
                        help="Test both signs of X, Y and Z at each distance in scene units")
    args = parser.parse_args()
    main(args.root, args.distances)
