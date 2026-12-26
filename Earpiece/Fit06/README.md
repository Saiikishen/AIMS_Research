# EEG 06 • Right-ear fit study

The standard tip and housing clear the reference ear in the displayed position. The closest rigid surface is only about 0.04 mm away, leaving very little margin. On the ten original right ears, a local repositioning search found a pose meeting the geometric criteria for four ears with the standard tip and six with the smaller tip. Both results include the original scan used to make the reference. They do not estimate population coverage.

This is a new dimensional reconstruction of the EEG concept images. No scale or tolerance was available for those images. The older earpiece model and Sculta project were left untouched. The files describe the wearable's external form. They do not include electronics, mounting mechanisms, manufacturing tolerances, material deformation or a working electrode system.

## Open the study

- [Interactive viewer](Fit-viewer.html) shows the **standard** tip on the scaled reference. Open in a WebGL 2 browser. Use Device, On ear or Ear, drag to rotate, scroll to zoom, or lower device opacity to see the underlying anatomy. Skin-facing isolates the device. The embedded ear is cropped for display. No network connection is needed.
- [Fit data](fit-data/) contains the original compressed scan archive and its license. The four CSV files in this directory retain the revision 06 measurements.
- [Reference fit](Fit.png) and [skin-facing surfaces](Inside.png) are renders of the tested CAD. The metal pad faces the scalp above the upper rim of the ear. The dark window faces the skin anterior to the ear. Between the window and the tip is the recess intended for the tragus.
- Standard assembly in [STEP](EEG-06.step) or [GLB](EEG-06.glb). Small-tip assembly in [STEP](EEG-06-small.step) or [GLB](EEG-06-small.glb). The [small tip alone](Small-tip.step) uses the same origin so it can replace the standard tip. The assemblies have nine closed solids each. Do not install both tips at the same time.

## Dimensions

All lengths are in mm. X points toward the face, Y into the head and Z upward. STEP uses millimetres. GLB uses metres and the usual Y-up convention. These are prototype design values and approximate measurements of the modeled surfaces.

| Feature | Dimensions | Interpretation |
| --- | --- | --- |
| Reference right ear | 61.69 high × 31.48 broad | Approximate mean targets. Breadth uses the attachment line as the reference. |
| External device | 60.9 fore–aft × 63.9 high × 28.2 deep | Axis-aligned span, including the rear arm |
| Front housing | 30.9 fore–aft × 32.0 high | Includes the broad forward extension |
| Scalp EEG pad | 15.0 × 4.6 | Before edge rounding. Center at X −12.5, Y −6.48, Z 41.6 |
| PPG window | 5.6 × 7.2 | Before edge rounding. Center at X 12.4, Y −0.04, Z 1.0. Internal component fit remains unverified. |
| Tragus relief | 2.34 deep at center | Difference from the uncut housing along Y at X 2, Z 0.5. The shaping tool is 8.6 × 16.8. |
| Standard tip | 11.1 × 13.9 | Maximum modeled X and Z spans of the skirt |
| Small tip | 9.5 × 11.6 | Same neck interface and taper end as the standard tip |
| Tip end | 4.6 × 5.1 | Central bore in the tip only. The skirt sits in the bowl of the ear. Skirt width is not a canal diameter. |

The design shifts the front housing outward, gives the tragus clearance, angles the sensor faces toward the skin, and curves the rear arm inward. The soft tip is modeled in its undeformed shape. TIP_REACH in device.py is measured from the coordinate datum, not from the ear canal entrance. The bore ends at the modeled neck. A ventilation path through that neck has not been designed.

## What the geometry showed

For the standard assembly against the scaled reference there were zero intersecting triangle pairs and zero negative distances at 47,577 sampled device points. The front housing came within 0.73 mm of the ear, the bridge within 0.94 mm and the rear arm within 0.04 mm. At the closest point, the standard tip was effectively coincident with the mesh. Its contact force is unknown.

| Flat surface on the reference | Center gap | Median gap | Maximum gap | Sample points within 0.5 mm |
| --- | ---: | ---: | ---: | ---: |
| EEG pad | 0.02 | 0.11 | 0.33 | 23,456 of 23,456 |
| PPG window | 0.14 | 0.14 | 0.20 | 12,460 of 12,460 |

The face check uses a 0.05 mm grid on each planar region after excluding the rounded edge and a second 0.10 mm grid as a cross-check. Only about 45% of the EEG face samples and 9% of the PPG samples were within 0.10 mm. Values describe proximity to triangles. Small numerical differences can be below the resolution of the scan, landmark placement or a fabricated part.

| Configuration | Scans meeting the criteria | Cases |
| --- | ---: | --- |
| Standard in the original registered position | 1 of 10 | 06 |
| Standard after local repositioning | 4 of 10 | 01, 04, 06, 07 |
| Smaller tip after local repositioning | 6 of 10 | 01, 03, 04, 06, 07, 08 |

For scans 03 and 08, putting the standard tip into the successful small-tip pose produced 0.88 and 0.30 mm of overlap respectively. On the scaled reference, switching to the smaller tip in the original position increased the tip gap to 0.96 mm. The gap dropped to 0.19 mm after repositioning. This supports keeping both sizes for physical comparison.

Four cases remained outside the criteria with the small tip. In 02 the bridge, EEG pad and tip overlapped and the PPG center was 1.44 mm away. In 05 the pad edge overlapped even with a center gap of 1.03 mm. In 09 and 10 there was no overlap but one or both sensor centers exceeded the 0.5 mm threshold. Case 10 was borderline at 0.508 mm. The threshold is an engineering assumption for this study and a tiny difference across that boundary has no established practical significance.

An adjustable pad angle and independently compliant sensor mounts are worth exploring. Physical trials should check retention, comfort and contact across the face during jaw and head movements. This static test cannot establish tissue pressure, safe insertion depth, sustained contact, vessel location, signal quality or reduction of motion artifacts. The scan geometry contains no target vein data.

## Reference and test method

1. The sizing targets are the weighted means for right ears calculated from eight age and sex subgroups in tables 3, 5, 7 and 9 of [Japatti et al. (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6018292/). The sample comprised 505 adults aged 18–64 in Maharashtra. The subgroup counts in age order, male then female, were 49, 107, 65, 85, 56, 55, 55 and 33. This is one regional reference. Ear breadth in the paper runs from the attachment line to the farthest helix point.
2. The [IHA v1 database](https://zenodo.org/records/5528766) contains ten head and external ear geometries. The right ear of case 06 was chosen as a starting shape. A manual reading of its projected relief at 0.5 mm spacing gave a height of about 64 mm and a breadth of about 30 mm, using X = 0 as a proxy for the attachment line. Scaling X by 31.48/30 and Z by 61.69/64 while retaining Y gives the reference. Its local contours come from a single scan. This is neither a statistical mean 3D surface nor an eleventh independent person.
3. All ten original right ears were also checked at their native scale. The local Y datum is the median skin coordinate in a region near X = 14 and Z = 0. The initial placement uses this alignment and the dataset axes. A 0.5 mm voxel distance field guides a bounded local pose search. Nearest-triangle distances then refine the pose. Translation is limited to ±3 mm per axis and each rotation-vector component to ±7°. The small-tip search starts at the standard result and is subject to the same total bounds. The search can miss other feasible placements.
4. Each final placement uses signed closest distances from mesh vertices plus deterministic area-weighted samples to scan triangles, and an independent triangle-pair collision test. Each standard pose has 47,577 points and each small-tip pose 46,679. To meet the criteria, no triangles may intersect, every sampled clearance must be nonnegative, and the two sensor center gaps and the closest tip gap must each fall between 0 and 0.5 mm inclusive. Contact at a particular anatomical subregion, the path to put on the device and dynamic behavior were not tested.
5. [screen.csv](screen.csv) records the reference, fixed and repositioned standard poses. [samples.csv](samples.csv) contains closest standard points by part. [small.csv](small.csv) has the smaller-tip results and [comparison.csv](comparison.csv) the matched-position checks. Part columns and hard_min are minimum sampled gaps. Negative numbers indicate penetration. The crossings column counts reported triangle pairs. The last six columns are translations in mm followed by the rotation vector in degrees. Displayed results are rounded.

## Reproduction

The scripts use the Python environment bundled with FreeCAD 1.1 on Windows, including Part, MeshPart, NumPy, SciPy and VTK. They read the compressed archive directly from `fit-data/IHA_database_v1.zip` beside the scripts. This local folder is excluded from Git. On another machine, restore the archive and license from [IHA v1](https://zenodo.org/records/5528766) or set `EAR_ARCHIVE` to the archive's full path. Its published MD5 is `e6d470c70a7273c06dfb12e779bc767f`.

For a new revision, work in a separate folder with copies of the Python files and `viewer.html.in`. Point `EAR_ARCHIVE` at this revision's ZIP to reuse the same data. Running the commands below in this directory replaces the current model exports, viewer and CSVs.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$python = 'C:\Program Files\FreeCAD 1.1\bin\python.exe'
& $python .\study.py
& $python .\facecheck.py
& $python .\tip_option.py
& $python .\compare.py
```

These commands regenerate the geometry, viewer, numerical results and flat-face measurements. The static renders document revision 06 and do not update automatically. For CAD exports alone, run `export.py` with the same Python interpreter. To change the design, edit the constants and section coordinates in device.py. If changing the sensor face angles, update the corresponding transforms in facecheck.py. Keep the component ordering when adapting the search.

## Credits and reuse

R. Roden and M. Blau (2020), *The IHA database of human geometries including torso, head and complete outer ears for acoustic research*, Inter-Noise, Seoul, pp. 4226–4237. R. Roden and M. Blau (2021), [IHA database v1, DOI 10.5281/zenodo.5528766](https://doi.org/10.5281/zenodo.5528766). © Jade Hochschule, Oldenburg, Institut für Hörtechnik und Audiologie.

The viewer and ear rendering use case 06 cropped, aligned, scaled and rendered under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The original scans remain in the local fit-data folder with their license. The standalone device STEP and GLB files contain only device solids or meshes.
