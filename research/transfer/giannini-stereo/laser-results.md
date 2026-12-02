# W10 independent laser evaluation

The frozen Giannini stereo addition filled real holes in a second building’s mesh. About two thirds of newly covered laser sites were accurate within 5 cm on each viewpoint. The same pass also closed surveyed sightlines. From scanner 3, the guard prevented 32 of the 341 new obstructions caused by stereo, leaving 309. Retain the method as a measured coverage option on well-registered multi-view imagery. These measurements do not support a claim that every added face is reliable.

## Measured geometry

Each viewpoint samples the same 12 × 8 m rectangle. Missing hits count as incorrect. Scanner 2 supported 6,801 of 60,000 normal-depth sites and 1,387 positive through-rays. Scanner 3 supported 23,450 of 60,000 sites and 15,959 positive through-rays. Rates across stations should be kept separate because scanner coverage and angles differ. The through-ray and normal-depth tests have separate denominators.

| Mesh | Faces | S2 covered | S2 correct ≤5 cm | S2 blocked beams | S3 covered | S3 correct ≤5 cm | S3 blocked beams |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full flat plane | 2 | 6,801 | 2,070 | 1,387 | 23,450 | 15,504 | 15,959 |
| Sparse footprint flattened | 2,946 | 3,999 | 1,704 | 743 | 17,648 | 13,423 | 860 |
| Sparse measured photo geometry | 2,946 | 3,999 | 3,105 | 24 | 17,648 | 14,340 | 187 |
| Sparse + stereo | 12,341 | 5,012 | 3,786 | 26 | 19,803 | 15,739 | 528 |
| Sparse + guarded stereo | 12,161 | 5,012 | 3,786 | 26 | 19,747 | 15,739 | 496 |

The guarded mesh kept all previously correct sparse sites. Its 1,013 new station-2 hits included 681 within tolerance and 332 outside it. On station 3 the analogous counts were 2,099, 1,399 and 700. Absolute errors on previously covered sites stayed identical for both scanners. Mean absolute error on **all covered** sites increased from 3.50 to 4.74 cm at scanner 2 and from 2.96 to 3.98 cm at scanner 3 (see exact values in the receipts). Scanner 3 still had 3,703 measured sites missing from the guarded mesh. At scanner 3 the full plane came within 235 correct sites of guarded stereo, while blocking every positive beam. Both tests are needed to interpret this wall.

## Replay

From the repository root, after the constructor has produced its five exports, use the project Python environment. On the original workstation, that interpreter was `/tmp/worldblox-env/bin/python`.

```sh
export PYTHONPATH=.
for station in 2 3; do
  python research/transfer/giannini-stereo/grade.py prepare --station "$station"
  python research/transfer/giannini-stereo/grade.py evaluate --station "$station"
done
```

The prepare phase needs only the published station PLYs, their registration, and the sealed photo-only frame. It reproduces the positive beam IDs, directions, ranges, stable depth sites, coverage gaps, and reference hashes. Evaluation requires the sealed GLBs and verifies their SHA-256 digests. The analytic full plane agreed with every normal and oblique control sample within 20 µm. A separate 3D ray implementation cross-checked eight representative beams per model per station. Raw per-site predictions and reference arrays are in the ignored build folder. The checked-in station receipts retain their hashes and denominators. [Registered grading rules](grade-protocol.md) · [Station 2 results](scanner2-grade.json) · [Station 3 results](scanner3-grade.json) · [Source construction hashes](construction.json)

This is one photo-selected rectangle in ETH3D’s façade dataset, with calibrated images and laser stations in a shared coordinate system. Each scanner provides evidence independent of the reconstructed photo geometry. The two scans see overlapping portions of the same wall. This study does not measure worldwide input coverage, the cost of acquiring registered imagery, full-building completeness or semantic window identity. Earlier studies used both stations for other tests on this scene. [ETH3D data and camera/scan conventions](https://www.eth3d.net/documentation)
