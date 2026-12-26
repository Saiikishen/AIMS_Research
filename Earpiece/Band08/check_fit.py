"""Rigid, bilateral check on the same scaled IHA 06 reference as Fit06.
Run with FreeCAD Python: check_fit.py [EEG-08.glb]. Prints results only.
A positive distance is a gap. This static test does not predict contact force.
"""
import json
from pathlib import Path
import sys

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "Fit06"))
from anatomy import poly
from study import subject


def meshes(path):
    """Read the untransformed, packed geometry emitted by Fit06/glb.py."""
    data = path.read_bytes()
    assert data[:4] == b"glTF" and data[16:20] == b"JSON"
    end = 20 + int.from_bytes(data[12:16], "little")
    doc = json.loads(data[20:end])

    def array(index):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        assert "byteStride" not in view and acc["componentType"] in (5125, 5126)
        offset = end + 8 + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dtype = "<f4" if acc["componentType"] == 5126 else "<u4"
        return np.frombuffer(data, dtype, 3*acc["count"] if dtype == "<f4" else acc["count"],
                             offset).reshape(-1, 3)

    for node in doc["nodes"]:
        assert not set(node).intersection({"matrix", "rotation", "scale", "translation", "children"})
        prim, = doc["meshes"][node["mesh"]]["primitives"]
        v = array(prim["attributes"]["POSITION"])[:, [0, 2, 1]] * [1000., -1000., 1000.]
        yield node["name"], v, array(prim["indices"]).astype(np.int64)


def face_samples(v, f):
    """Find the broad planar face directed toward the head and its area centroid."""
    tri = v[f]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area2 = np.linalg.norm(normal, axis=1)
    inward = -np.sign(v[:, 1].mean())
    i = np.argmax(np.where(normal[:, 1]*inward > .5*area2, area2, 0))
    n = normal[i]/area2[i]
    plane = np.abs((tri - tri[i, 0]) @ n).max(axis=1) < .002
    assert area2[plane].sum() > 2., "No inward planar sensor surface"
    face = tri[plane]
    center = np.average(face.mean(axis=1), weights=area2[plane], axis=0)
    edge = np.unique(face.reshape(-1, 3), axis=0)
    # Sample concentric rings on the convex sensor face.
    samples = center + np.linspace(.1, 1., 10)[:, None, None]*(edge-center)
    return np.vstack((center, samples.reshape(-1, 3)))


def crossings(v, f, lower, upper, p, t):
    # Retain every scan triangle whose bounds overlap this part's padded bounds.
    mask = ((upper >= p.min(0)-.01) & (lower <= p.max(0)+.01)).all(axis=1)
    if not mask.any():
        return np.empty(0, int)
    indices, local = np.unique(f[mask].ravel(), return_inverse=True)
    hit = vtkCollisionDetectionFilter()
    hit.SetInputData(0, poly(v[indices], local.reshape(-1, 3)))
    hit.SetInputData(1, poly(p, t))
    hit.SetMatrix(0, vtkMatrix4x4())
    hit.SetMatrix(1, vtkMatrix4x4())
    hit.SetNumberOfCellsPerNode(16)
    hit.SetCollisionModeToAllContacts()
    hit.Update()
    return vtk_to_numpy(hit.GetContactCells(1)).copy() if hit.GetNumberOfContacts() else np.empty(0, int)


def check(path):
    v, f = subject(0)
    v[:, 1] -= 75.22647094726562  # Undo right cheek registration, keep X/Z scaling.
    lower, upper = v[f].min(1), v[f].max(1)
    distance = vtkImplicitPolyDataDistance()
    distance.SetInput(poly(v, f))
    pieces = list(meshes(path))
    total = 0
    print("Part                          Pairs   Sensor gaps (mm)   center    min    max")
    for name, p, t in pieces:
        ids = crossings(v, f, lower, upper, p, t)
        total += len(ids)
        detail = ""
        if len(ids):
            clash = p[t[ids]].reshape(-1, 3)
            detail = f"  XYZ bounds {clash.min(0).round(1)} to {clash.max(0).round(1)}"
        if "EEG electrode" in name or "PPG window" in name:
            d = np.array([distance.EvaluateFunction(q) for q in face_samples(p, t)])
            detail = f"                    {d[0]:6.3f} {d.min():6.3f} {d.max():6.3f}" + detail
        print(f"{name:29s} {len(ids):5d}{detail}", flush=True)
    print(f"{path.name}: {len(pieces)} parts, {total} intersecting triangle pairs")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "EEG-08.glb")
