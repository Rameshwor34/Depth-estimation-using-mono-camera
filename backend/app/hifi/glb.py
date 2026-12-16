"""Minimal glTF 2.0 binary writer: indexed geometry, UVs, JPEG textures, unlit sRGB.

No third-party dependency, so it works offline in Docker. Texture tiles carry
gutters (copied neighbouring pixels) and half-texel-correct UVs so no seam lines
appear between tiles.
"""
from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

LINEAR_MIPMAP_LINEAR = 9987
LINEAR = 9729
CLAMP_TO_EDGE = 33071


@dataclass
class Primitive:
    positions: np.ndarray
    uv: np.ndarray
    indices: np.ndarray
    texture: Image.Image | None = None
    name: str = ""


@dataclass
class GlbNode:
    name: str
    primitives: list[Primitive]
    extras: dict = field(default_factory=dict)


def _pad4(data: bytes, pad: bytes = b"\x00") -> bytes:
    return data + pad * ((4 - len(data) % 4) % 4)


def write_glb(path: Path, nodes: list[GlbNode], jpeg_quality: int = 92, extras: dict | None = None) -> dict:
    blob = bytearray()
    views, accessors, images, textures, materials, meshes, gnodes = [], [], [], [], [], [], []

    def add_view(data: bytes, target: int | None = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **({"target": target} if target else {})})
        blob.extend(data)
        return len(views) - 1

    def add_accessor(arr: np.ndarray, ctype: int, kind: str, target: int, minmax: bool = False) -> int:
        view = add_view(arr.tobytes(), target)
        acc = {"bufferView": view, "componentType": ctype, "count": int(arr.shape[0]), "type": kind}
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    for node in nodes:
        prims = []
        for prim in node.primitives:
            if len(prim.indices) == 0:
                continue
            pos = np.ascontiguousarray(prim.positions, np.float32)
            uv = np.ascontiguousarray(prim.uv, np.float32)
            idx = np.ascontiguousarray(prim.indices, np.uint32).reshape(-1)
            attrs = {"POSITION": add_accessor(pos, 5126, "VEC3", 34962, True),
                     "TEXCOORD_0": add_accessor(uv, 5126, "VEC2", 34962)}
            ind = add_accessor(idx.reshape(-1, 1), 5125, "SCALAR", 34963)
            accessors[ind]["type"] = "SCALAR"
            mat = {"name": prim.name or node.name, "doubleSided": True,
                   "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
                   "extensions": {"KHR_materials_unlit": {}}}
            if prim.texture is not None:
                buf = io.BytesIO()
                prim.texture.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
                images.append({"bufferView": add_view(buf.getvalue()), "mimeType": "image/jpeg"})
                textures.append({"source": len(images) - 1, "sampler": 0})
                mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(textures) - 1}
            materials.append(mat)
            prims.append({"attributes": attrs, "indices": ind, "material": len(materials) - 1})
        meshes.append({"name": node.name, "primitives": prims})
        gnodes.append({"name": node.name, "mesh": len(meshes) - 1, "extras": node.extras})

    gltf = {
        "asset": {"version": "2.0", "generator": "DepthRoom HiFi"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": list(range(len(gnodes))), "extras": extras or {}}],
        "nodes": gnodes, "meshes": meshes, "materials": materials, "accessors": accessors,
        "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
        "samplers": [{"magFilter": LINEAR, "minFilter": LINEAR_MIPMAP_LINEAR, "wrapS": CLAMP_TO_EDGE, "wrapT": CLAMP_TO_EDGE}],
    }
    if images:
        gltf["images"], gltf["textures"] = images, textures
    js = _pad4(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    bin_chunk = _pad4(bytes(blob))
    total = 12 + 8 + len(js) + 8 + len(bin_chunk)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON")); fh.write(js)
        fh.write(struct.pack("<I4s", len(bin_chunk), b"BIN\x00")); fh.write(bin_chunk)
    return {"bytes": total, "textures": len(images), "primitives": sum(len(m["primitives"]) for m in meshes)}


def read_glb_json(path: Path) -> dict:
    data = Path(path).read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2
    length, kind = struct.unpack_from("<I4s", data, 12)
    assert kind == b"JSON"
    return json.loads(data[20:20 + length])
