# W04 · Geolocating the Campanile in a released drone survey

An existing drone capture provides real facade and roof measurements for Sather Tower. A single registration ties all 305 calibrated viewpoints to the campus grid. On the tower, 465 independent airborne returns lay a median **0.72 m** from the photographic point cloud. This result supports tracking exterior features at landmark scale. Window-frame placement would need substantially more accurate absolute control.

## Recovering the observations

The authors describe a 2022 DJI drone flight, two extra videos, a panorama and COLMAP reconstruction. The main branch holds the README and an evaluation script. Its linked Google Drive folder opened under the expected title but returned zero file rows through both public listings. An earlier public Git commit preserves the actual data. We fetched 11 original 3757 × 2110 undistorted images by ZIP ranges from the Git LFS object, the 305 camera poses, the 358,306-point source reconstruction, and the 8192 × 4096 DJI panorama. The 1997 film and radiance-field renders supplied zero measurement points. [Project release](https://github.com/jingweim/campanile-data) · [Historical tree](https://github.com/jingweim/campanile-data/tree/572aadac799f2ed3b05f5a9aeb2e8e9abb7da908) · [Checksums and acquisition details](source.json)

The undistorted cameras share one PINHOLE calibration. Transforming all 305 binary COLMAP camera centers into the released Instant-NGP coordinates produced a maximum residual of 1.11×10⁻¹⁰ in normalized coordinates. These coordinate conventions are internally consistent. Their scale and location in Berkeley still need ground controls. The separate panorama includes geographic coordinates and a nominal altitude, but its XMP explicitly marks GPS invalid and its EXIF GPS status is V. The checked video chunk contained a single video track. The registration below uses the public survey grid. [COLMAP file specification](https://colmap.github.io/format.html) · [Binary camera and panorama inspection](source.json)

Neither the current nor recovered Git tree lists a dataset license. The repository's only issue asks for a license and has no author reply. Public redistribution rights for the drone images and source point cloud are unverified. This directory contains the measurement program, numerical labels and receipts. Raw media and the original point cloud are cached locally under the ignored build directory. [License request](https://github.com/jingweim/campanile-data/issues/1)

## Registration and independent evaluation

The fit uses five hand-identified **ground** controls from the garden paths, plazas and planters around the tower. For each control, we triangulated its image position in the supplied camera frame and assigned its campus coordinates from NAIP plus measured 2021 ground elevation. The fitted scale is 15.831 m per original COLMAP unit. When each control was removed in turn, prediction errors ranged from 1.92 to 3.60 m (median 2.08 m). The repeatable component is the rig registration and evaluation. This trial used manual correspondence labels for a single known landmark. [Frozen protocol](protocol.md) · [All observations](labels.json) · [Fit and individual residuals](fit.json) · [California NAIP service](https://gis.wildlife.ca.gov/images/rest/services/Base_Remote_Sensing/NAIP_2022_4Band/ImageServer) · [2021 source survey](https://www.fisheries.noaa.gov/inport/item/71712)

Four source frames per feature located the slender finial and the white-roof/green-cap junction. They are separated by **4.97 m vertically** in the registered frame. Median reprojection residuals were 9.22 pixels for the finial in its two reserved views and 5.66 pixels for the roof junction in its five reserved views (3757-pixel image width). These views were withheld from target triangulation and still participated in the author's original camera bundle. Wide image baselines help recover relative geometry, while placement also inherits the ground-control errors. [Camera and target residuals](fit.json)

The finial landed inside the mapped footprint, 3.10 m from its centroid, at **187.65 m NAVD88**. The highest genuine 2018 airborne return in the tower footprint plus 2 m reached 188.56 m NAVD88. Its horizontal separation from the estimated tip was 2.71 m. A thin finial is an uncertain airborne target. Estimated height above nearby 2021 ground was 89.12 m, 4.45 m below the university's nominal 307 ft (93.57 m). Grade reference, airborne sampling and registration error all matter. [Independent survey](https://www.fisheries.noaa.gov/inport/item/58957) · [University tower height](https://visit.berkeley.edu/campus-attractions/campanile) · [Mapped footprint](https://www.openstreetmap.org/way/24024507)

The unchanged ground transform placed 40,099 sparse photo points within the preregistered tower crop over 25 m above ground. The following nearest-point distances include every eligible independent 2018 first return. They combine position uncertainty, the actual distribution of photographic features, and differences between surveys. [Cloud protocol](cloud-protocol.md) · [Grader and source-node hashes](results.json)

| Height above ground | Photographic points | Independent returns | Median separation | 90th percentile | Within 2 m |
|---|---:|---:|---:|---:|---:|
| 25–55 m | 5,703 | 74 | 1.28 m | 2.07 m | 64 |
| 55–75 m | 31,948 | 238 | 0.47 m | 1.29 m | 237 |
| ≥75 m | 2,448 | 153 | 0.92 m | 1.51 m | 147 |
| Overall | 40,099 | 465 | 0.72 m | 1.56 m | 448 |

The scale and location fit used no tower roof samples, tower height, or 2018 returns. Sparse photographic tracks establish the existence of observed exterior points. They do not define building surfaces between those points or certify individual windows. This single flight's coverage centers on Sather Tower. No candidate was added to campus v4.

## Replay

Run from the repository root with the research Python environment and the existing Berkeley survey/OSM cache. The source reader downloads selected objects and verifies their hashes. The fit produces local grid **east, north (negative grid south), NAVD88 up** coordinates in metres. The grader verifies the original camera registration and point-cloud hash before reading independent LAZ nodes.

```sh
export PYTHONPATH=.
python research/berkeley/campanile-views/source.py
python research/berkeley/campanile-views/register.py
python research/berkeley/campanile-views/grade.py
python -m pytest -q research/berkeley/campanile-views/test_geometry.py
```

The eleven frames in this experiment are the deterministic numbered sample listed in the protocol. Ground image coordinates are in 1200 × 674 previews, and tower labels are original-resolution pixels indicated by a third entry equal to one. NAIP coordinates use the 3× visualization of a 260 × 260 native pixel crop with native origin (1268, 542). The public survey EPT sources, exact frames, raw-file SHA-256, labels, camera intrinsics and ground survey identify the replay inputs.
