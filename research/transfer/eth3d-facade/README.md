# F32 · Whole-frame window geometry on ETH3D facade

Six selected construction images produced 30 selective openings across two disjoint camera groups. Two other images supplied 50 eligible window sightings for scoring. **Twenty-six matched visually and 23 also had a median perimeter-to-scan distance within 0.10 m.** The algorithm used zero local construction annotations. Selection relied only on camera poses. Labels, image hashes and aperture-by-aperture measurements are retained. Four group A quads project outside the image audit region. Sightings across two frames can describe the same physical aperture. [Frozen protocol](PROTOCOL.md) · [Camera group A](a-split.json) · [Camera group B](b-split.json) · [All four grades](results.json)

| Group and method | Exported | Matched / observed | Missed | Unmatched in scope | Matched and ≤0.10 m laser median |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, sparse | 24 | 20/33 | 13 | 0 | 17 |
| A, selective | 24 | 20/33 | 13 | 0 | 17 |
| B, sparse | 5 | 5/17 | 12 | 0 | 5 |
| B, selective | 6 | 6/17 | 11 | 0 | 6 |

The extra group B opening is a 1.66 × 2.65 m flat quad, with 0.771 IoU and 0.022 m median perimeter-to-scan distance. The methods hit zero of 20 fixed solid-wall probes. Three otherwise matching A apertures had median perimeter distances of 0.407, 0.422 and 0.662 m; the last still overlapped the photo by 0.892 IoU. A one-metre shift parallel to the wall gives a 0.068 m median of the per-quad medians in A, which limits what these surface distances say about exact lateral placement. [Group A detailed score](a-selective-score.json) · [Group B detailed score](b-selective-score.json)

ETH3D publishes 76 photographs and supplied metric calibrations for this scene. The two source triples used three whole-frame detections each, taking 17.56 s across six local CPU forwards. Original/selective geometric construction took 1.83/2.32 s in A and 2.45/3.09 s in B. Five of 29 primary A detections and four of ten B detections produced no selective geometry. Two independent photo reviews supplied 33+17 boxes, 20 solid points and eight ambiguous or excluded notes. The 32,453,676 laser observations across three registered scanner stations entered F32 grading only. Camera and scanner alignment comes from the benchmark, and camera poses are already registered to its survey frame. [Manual image A](a-labels.json) · [Manual image B](b-labels.json) · [Construction runtimes](construction-time.json) · [Calibration documentation](https://www.eth3d.net/documentation)

The benchmark is provided by Schöps, Schönberger, Galliani, Sattler, Schindler, Pollefeys and Geiger for the 2017 ETH3D stereo benchmark, under CC BY-NC-SA 4.0. These data and derived exports are for this research experiment. [Dataset, citation and license](https://www.eth3d.net/) · [Benchmark paper](https://www.eth3d.net/data/schoeps2017cvpr.pdf)

## Reproduction

From the repository root, download and extract the official [undistorted JPEG archive](https://www.eth3d.net/data/facade_dslr_undistorted.7z) and [evaluation laser archive](https://www.eth3d.net/data/facade_dslr_scan_eval.7z) under `build/eth3d-facade`. SHA-256 is `046e577388db0633eeb2d8d72da6a2de53857434b4a7a98e4c97485795f9ce82` for the image archive and `d686462d417fbea010d0021f918bec8b881444929ec06e3bd4e8a5230ebf59a8` for the scan archive. Run `scene.py` with the repo geometry environment; run `run_construction.py detect` with the frozen Grounding DINO environment; run `run_construction.py fit` and `score.py` with the geometry environment. All paths are under this directory. A fresh replay of all six detector forwards and both double-arm builds produced byte-identical proposals, geometry receipts and all four mesh exports. `score.py` reopens the exact GLB, hashes every scanner input and verifies its metric vertices against the construction receipt. [Construction geometry seals](sealed-geometries.json)
