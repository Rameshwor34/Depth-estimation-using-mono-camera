"""Rasterize DepthRoom GLBs from six directions including both poles (requires moderngl)."""
import csv
from pathlib import Path
import struct
import sys

import moderngl
import numpy as np

from app.hifi.glb import read_glb_json


def measure(ctx, program, frame, path):
    doc = read_glb_json(path)
    blob = path.read_bytes()
    start = 28 + struct.unpack_from("<I", blob, 12)[0]

    def buffer(idx, expected):
        acc = doc["accessors"][idx]
        assert acc["componentType"] == expected
        view = doc["bufferViews"][acc["bufferView"]]
        i = start + view.get("byteOffset", 0)
        return ctx.buffer(blob[i:i + view["byteLength"]])

    resources = []
    batches = []
    try:
        for node in doc["nodes"]:
            if set(node).intersection({"matrix", "rotation", "translation", "scale"}):
                raise ValueError("Only untransformed DepthRoom nodes are supported")
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                v = buffer(prim["attributes"]["POSITION"], 5126)
                i = buffer(prim["indices"], 5125)
                vao = ctx.vertex_array(program, [(v, "3f", "pos")], i)
                resources.extend([vao, v, i])
                batches.append((node["name"], vao))
        for shift in (0, .1):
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
            yield [path.parent.name, path.stem.split("_")[0], shift,
                   6 * frame.width * frame.height, *missed]
    finally:
        for resource in resources:
            resource.release()


def main(root):
    ctx = moderngl.create_standalone_context()
    frame = ctx.simple_framebuffer((512, 512), components=1)
    frame.use()
    program = ctx.program(vertex_shader="""#version 330
        in vec3 pos;
        uniform int axis;
        uniform float side, shift;
        void main() {
            vec3 p = pos - vec3(shift, 0., 0.);
            gl_Position = vec4(p[(axis+1)%3], p[(axis+2)%3], 0.001, side*p[axis]);
        }""", fragment_shader="""#version 330
        out vec4 color;
        void main() { color = vec4(1.); }""")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["scene", "mode", "x_offset_m", "rays", "missed_observed", "missed_combined"])
    for path in sorted(root.glob("*/*_high.glb")):
        out.writerows(measure(ctx, program, frame, path))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
