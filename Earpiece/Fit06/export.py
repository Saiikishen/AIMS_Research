"""Export both EEG 06 device variants with FreeCAD's Python. No scan data required."""
from pathlib import Path
import device
from glb import write_glb


def export(directory):
    directory = Path(directory)
    solids = device.components()

    def save_variant(name):
        path = directory / (name + ".step")
        device.Part.makeCompound(list(solids.values())).exportStep(str(path))
        meshes = [(key, *device.triangles(shape), *style)
                  for (key, shape), style in zip(solids.items(), device.COLORS)]
        write_glb(directory / (name + ".glb"), meshes)

    save_variant("EEG-06")
    original = device.TIP_WIDTH, device.TIP_HEIGHT
    try:
        device.TIP_WIDTH, device.TIP_HEIGHT = 9.4, 11.5
        solids["Ear tip"] = device.bud().Solids[0]
    finally:
        device.TIP_WIDTH, device.TIP_HEIGHT = original
    solids["Ear tip"].exportStep(str(directory / "Small-tip.step"))
    save_variant("EEG-06-small")


if __name__ == "__main__":
    export(Path(__file__).resolve().parent)
