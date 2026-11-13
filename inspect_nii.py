import nibabel as nib
import numpy as np
from pathlib import Path

files = [
    Path("/mnt/c/Users/saiik/Downloads/najuda/t1/NAJUDHA_MOHAMED_2540634.nii"),
    Path("/mnt/c/Users/saiik/Downloads/najuda/t1/label.nii"),
    Path("/mnt/c/Users/saiik/Downloads/najuda/ct/ct.nii"),
]

for p in files:
    if not p.exists():
        print(f"File not found: {p}")
        continue
    img = nib.load(str(p))
    data = img.get_fdata()
    print("=" * 50)
    print("Path:", p.name)
    print("Shape:", data.shape)
    print("Dtype:", data.dtype)
    print("Min / Max / Mean:", np.min(data), np.max(data), np.mean(data))
    unique_vals = np.unique(data)
    if len(unique_vals) <= 20:
        print("Unique values (label/mask):", unique_vals)
    else:
        print(f"Continuous intensities ({len(unique_vals)} unique values)")
    print("Affine diagonal:", np.diag(img.affine))

