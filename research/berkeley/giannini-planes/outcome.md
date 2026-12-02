# W11 · Finite planar surfaces on the Giannini entrance

The structural fit produced recognizable jamb and wall planes with fewer triangles than the earlier surface. Large portions of the façade still lack geometry. On 3,102 previously withheld local-depth sites, 455 of the guarded planar predictions landed within 5 cm. The original triangulation achieved 1,219 and the guarded stereo mesh 1,294. Keep the previous generator for measured surface coverage. The planar trial provides a useful view of supported structural layers; it falls short of a complete Giannini entrance.

| Reopened geometry | Held sites covered | Within 5 cm / 3,102 | Absolute depth error at covered sites | Entrance envelope covered | Premature held rays / 1,452 | Rays with no intersection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full mapped plane | 3,102 | 152 | 0.837 m | 100.0% | 659 | 50 |
| Flat plane on the sparse support | 2,004 | 127 | 0.793 m | 41.7% | 326 | 721 |
| W06 raw sparse triangles | 2,004 | 1,219 | 0.091 m | 41.7% | 69 | 530 |
| W09 guarded stereo | 2,256 | 1,294 | 0.120 m | 49.8% | 74 | 489 |
| W11 planar surfaces before the ray check | 1,335 | 494 | 0.192 m | 31.8% | 53 | 689 |
| W11 planar surfaces after the ray check | 1,197 | 455 | 0.186 m | 28.6% | 22 | 766 |

Of the 911 sites where the final planar and original sparse meshes both predicted depth, their mean errors were 0.133 m and 0.086 m, respectively. Planes reached 286 sites the sparse mesh missed, with 0.352 m mean error there, and lost 1,093 previously covered sites. On the oblique rays the final planar mesh fixed 55 premature sparse-model hits and introduced eight, including every held ray in the denominator. A smaller early-hit count accompanies substantially more rays with no surface at all.

## What generated the meshes

The 17,464 construction tracks yielded 12,798 occupied 8 cm voxels. After estimating local normals, 5,564 voxels qualified for orientation-constrained plane fitting. RANSAC and bounded 2D triangulation yielded 17 front-facing planes at multiple depths, seven side planes and six horizontal planes. Each patch requires local support, including recessed surfaces. Only Grounding DINO's **2D construction boxes from frame 230** determined the holes. The 3D openings from W07 used a different holdout split and did not enter this generator. No source pixels, fabricated glass or guessed wall thickness enter the exported neutral clay geometry.

The unguarded patches blocked 4,784 of the 1,057,144 construction rays already clear in the raw sparse mesh. Removing offending surface cells and merging the remaining coplanar cells left zero newly blocked construction rays after GLB reopening. The guarded result had 11 connected projected regions of at least 0.1 m² versus 47 for raw sparse triangles, but its largest continuous region covered 46.0 m² versus 46.8 m² for raw sparse and 70.6 m² for guarded stereo. Fewer regions also reflect discarded surface.

All image-space depths and controls share the same W06 camera bundle and original metric conversion. They do not give surveyed absolute building error. The Studio file uses the separately documented W08 toe-based geographic transform. The 2,639 faces were split across 30 named mesh parts, at most 458 triangles per part. Reopening and applying the transform independently gave a maximum corner discrepancy of 0.000031 m. The output preserves the supported construction surfaces in campus coordinates.

## Files and replay

- `build/giannini-planes/planar-studio.glb` is the Studio import candidate; use the campus meter-scale settings. The two other GLBs represent the initial W06 metric frame for a like-for-like shape comparison.
- `build/giannini-planes/clay-comparison.png` shows all four surfaces under the same projection and clay lighting.
- `construction.json` records each measured layer, source/occlusion counts, part sizes and hashes. `results.json` records the full held-out evaluations and overlaps.
- From the project root, run `build_planes.py` and then `check_planes.py` in this folder using the existing worldblox Python environment with pycolmap 4.2.1 and embreex. The study reads the cached campus, Giannini calibration, established source split, W07 construction proposals and W06/W09 baselines.
