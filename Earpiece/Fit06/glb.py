"""Export the rigid ear-fit assembly to one embedded binary glTF 2.0 scene."""

import json
from pathlib import Path
import struct

import numpy as np


def _linear(hex_color):
    rgb = bytes.fromhex(hex_color.lstrip("#"))
    if len(rgb) != 3:
        raise ValueError("Expected six hexadecimal digits for an sRGB color")
    return [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4
            for x in (value / 255 for value in rgb)] + [1.0]


def _geometry(points, faces):
    """Use corner angles so uneven triangulation does not bias smooth normals."""
    v = np.asarray(points, dtype=np.float64)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected finite XYZ positions")
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Expected in-range integer triangle indices")
    # Right-handed +X anterior, +Y medial, +Z superior to +X, +Z, -Y in metres.
    v = v[:, [0, 2, 1]] * [.001, .001, -.001]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    use = area2 > 0
    if not use.any():
        raise ValueError("Mesh contains no nondegenerate triangles")
    n[use] /= area2[use, None]
    normals = np.zeros_like(v)
    for k, (p, q, r) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
        angle = np.arctan2(area2, np.einsum("ij,ij->i", q - p, r - p))
        np.add.at(normals, f[:, k], n * angle[:, None])
    length = np.linalg.norm(normals, axis=1)
    valid = length > 1e-12
    normals[valid] /= length[valid, None]
    normals[~valid] = (0, 0, 1)  # isolated vertices still need unit normals
    return v.astype("<f4"), normals.astype("<f4"), f[use].astype("<u4")


def write_glb(path, parts):
    """Write iterable of (name, XYZ mm, triangles, sRGB hex, metal, roughness)."""
    asset = {"version": "2.0", "generator": "EEG 06 geometric fit"}
    nodes, meshes, materials, views, accessors = [], [], [], [], []
    binary = bytearray()

    def store(array, indices=False, bounds=False):
        # Every buffer element is a 32-bit scalar, ensuring four-byte alignment.
        info = {"bufferView": len(views), "componentType": 5125 if indices else 5126,
                "count": array.size if indices else len(array),
                "type": "SCALAR" if indices else "VEC3"}
        if bounds:
            info.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": array.nbytes,
                      "target": 34963 if indices else 34962})
        binary.extend(array.tobytes(order="C"))
        accessors.append(info)
        return len(accessors) - 1

    for name, points, faces, color, metallic, roughness in parts:
        vertices, normals, triangles = _geometry(points, faces)
        pbr = {"baseColorFactor": _linear(color), "metallicFactor": float(metallic),
               "roughnessFactor": float(roughness)}
        node = {"name": name, "mesh": len(meshes)}
        if name == "Anatomy":
            credit = "IHA v1, no. 06, Reinhild Roden & Matthias Blau (2021), cropped, scaled and aligned"
            asset["copyright"] = "Anatomy only — " + credit + " · CC BY-NC-SA 4.0"
            asset["extras"] = {
                "attribution": credit, "source": "https://zenodo.org/records/5528766",
                "license": "CC BY-NC-SA 4.0",
                "licenseUrl": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                "appliesTo": "Anatomy"}
            node["extras"] = asset["extras"]
        nodes.append(node)
        attrs = {"POSITION": store(vertices, bounds=True), "NORMAL": store(normals)}
        primitive = {"attributes": attrs, "indices": store(triangles, indices=True),
                     "mode": 4, "material": len(materials)}
        meshes.append({"name": name, "primitives": [primitive]})
        materials.append({"name": name, "pbrMetallicRoughness": pbr,
                          "doubleSided": name == "Anatomy"})

    if not nodes:
        raise ValueError("Cannot export an empty assembly")
    doc = {"asset": asset, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
           "nodes": nodes, "meshes": meshes, "materials": materials,
           "bufferViews": views, "accessors": accessors, "buffers": [{"byteLength": len(binary)}]}
    meta = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    meta += b" " * (-len(meta) % 4)
    with Path(path).open("wb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, 28 + len(meta) + len(binary)))
        stream.write(struct.pack("<I4s", len(meta), b"JSON"))
        stream.write(meta)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\x00"))
        stream.write(binary)
