"""Measure geometric proximity over the two flat sensor faces of the nominal fit.

Run in the same environment as study.py. Only reads the original IHA archive.
Area fractions refer to nearest-surface distance, not mechanical contact.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import device
from anatomy import exact
from study import subject


def sample_face(solid, size, pitch, angle, step):
    # Select the physical plane remaining after the edge roll and body trim.
    face = max((f for f in solid.Faces if isinstance(f.Surface, device.Part.Plane)),
               key=lambda f: f.normalAt(0, 0).y)
    center = np.array(tuple(face.CenterOfMass))
    # Extrinsic X then Z rotations as in device.rounded().
    rotation = Rotation.from_euler("xz", [pitch, angle], degrees=True)
    assert np.allclose(rotation.apply([0, 1, 0]), tuple(face.normalAt(0, 0)))
    width, height = np.array(size) - 2 * .20
    radius = min(size) * .43 - .20
    assert abs(width * height - (4 - np.pi) * radius**2 - face.Area) < 1e-5

    # Uniform midpoint cells retained if their centers are inside the face.
    def midpoints(length):
        count = round(length / step)
        assert np.isclose(count * step, length)
        return (np.arange(count) + .5) * step - length / 2

    x, z = np.meshgrid(midpoints(width), midpoints(height))
    dx = np.maximum(abs(x) - width / 2 + radius, 0)
    dz = np.maximum(abs(z) - height / 2 + radius, 0)
    mask = dx**2 + dz**2 <= radius**2
    local = np.column_stack([x[mask], np.zeros(mask.sum()), z[mask]])
    return center, face.Area, center + rotation.apply(local)


def main():
    gap = exact(*subject(0))
    solids = device.components()
    for part, size, pitch, angle in [
        ("EEG pad", device.EEG_SIZE, 3.4, 3.15),
        ("PPG window", device.PPG_SIZE, 4.2, -3.0)
    ]:
        for step in (.1, .05):
            center, area, pts = sample_face(solids[part], size, pitch, angle, step)
            d = gap(pts)
            print(f"{part}   {step} mm pitch   {len(d)} points   {area:.3f} mm^2")
            print(f"  center {gap(center[None, :])[0]:.5f} mm")
            print(f"  min/median/max {d.min():.5f} / {np.median(d):.5f} / {d.max():.5f} mm")
            for limit in (.1, .25, .5):
                print(f"  within 0 to {limit} mm   {np.mean((d >= 0) & (d <= limit)):.3%}")


if __name__ == "__main__":
    main()
