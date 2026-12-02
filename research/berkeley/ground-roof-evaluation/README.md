# Berkeley ground and roof checks

Run these commands from the project root using the project’s Python 3.12 environment. The measurements use the Berkeley OSM snapshots, primary Alameda 2021 LiDAR and an independent 2018–19 flight identified by hash in the reports. Retain the pinned source cache when replaying. The large point clouds, exported scenes and dependencies live outside this directory.

## South Hall roof comparison

The comparison reads the actual South Hall shell from the Worldblox tile GLB and the solid produced by native Roofer 1.0.0. Reproduce Roofer’s two runs and its GLB with the [native setup](../roofer/README.md). The Roofer input that produced a solid uses inferred class-6 building labels on the measured 2021 point cloud. The original classifications produced a footprint only. Roof surfaces use the UTM zone 10N input coordinates and NAVD88 elevations. The exporter converts to Worldblox’s regional east/up/south meter frame and records the GLB origin in its run manifest. The scorer restores that origin and the Worldblox tile transform before tracing rays.

The original evaluation chose a 2.5 m lattice inside the footprint before inspecting Roofer output. It retained finite older surface returns above modeled terrain by at least 1.4 m. In a 1–10 m exterior annulus, 130 direct ground pairs gave median older-minus-newer elevation −0.05056 m and median absolute deviation 0.02281 m. Subtracting that median from the older elevations aligns the reference without fitting roof heights.

| South Hall measure | Worldblox | Roofer |
| --- | ---: | ---: |
| Positions hit / 121 eligible | 121 | 120 |
| Median absolute error, 120 paired positions | 0.436 m | 0.133 m |
| 90th-percentile absolute error, same positions | 1.375 m | 1.732 m |
| Mean absolute error, same positions | 0.753 m | 0.600 m |
| Triangles in the complete exterior shell | 972 | 434 |

The reference is an airborne surface proxy. Trees, equipment and physical changes between surveys may affect individual residuals. The sample covers one building. Its grading says nothing about wall openings or ground-level appearance. See the [paired counts and source hashes](paired-results.json) and [individual sampled locations](paired-samples.csv).

```sh
bench=research/berkeley/ground-roof-evaluation
PYTHONPATH=. python "$bench/compare_roofer.py" --worldblox build/berkeley-walking-scale \
  --roofer-dir build/roofer-south-hall --out build/replay-roofer-grade
```

## Rejected planar roof candidate

The development-only candidate fits up to eight robust planes from the primary samples allowed by the frozen spatial training mask. A roof vertex snaps only where the nearest samples support the plane and its height agrees with the existing estimate. The original connectivity, triangle budget and grader stay fixed. The script rebuilds the 17 named development cases, exports and reloads each shell, and grades 3,152 withheld positions. No later-flight or eastern test positions are used. [Frozen split](../split.json) · [Development measurements](development-planes.json)

Median error decreased from 0.229 to 0.214 m. The 90th-percentile error rose from 1.313 to 1.378 m and the combined development score fell from 0.5050 to 0.5023. The length-weighted fraction of adjacent roof edges with normals within one degree rose from 15.6% to 29.7%. We kept the released roof policy.

```sh
PYTHONPATH=. python "$bench/evaluate_plane_candidate.py" \
  --output build/replay-roof-planes/development-planes.json
```

## Route burial across the complete grid

The report grades the rendered route material against the exported ground at the centerlines of mapped outdoor ways. Worldblox groups scenery by material, so overlapping objects can provide a ray hit. This is an asset consistency check. It does not test street alignment against an independent photograph. Ordinary paths now follow the same triangulation as the terrain. Stairs and bridge decks retain their independently constructed heights.

Both runs cover 2,577 distinct ways and 19,263 centerline samples. There were 520 locations more than 2 cm below terrain in the baseline. The revised build resolved 408 and introduced zero new flagged locations. The 112 persistent locations comprise 108 stair and four bridge samples. Ordinary roads and paths improved from 404 buried samples to zero. Both builds passed mesh topology checks and 115 terrain seam checks. [Measured baseline and revised outputs](route-comparison.json)

The baseline was exported at commit `2578c23`. To recreate it with the pinned cache, use a fresh output directory. Generate the revised campus with the current generator and that same cache. A revised build can also contain exterior details added independently of the draping change. Both assembly hashes are recorded for traceability.

```sh
project_root="$PWD"
baseline_code="$project_root/build/baseline-code-2578c23"
mkdir -p "$baseline_code"
git archive 2578c23 | tar -x -C "$baseline_code"
(cd "$baseline_code" && python -m worldblox.build --cache "$project_root/.cache" \
  --policy worldblox/data/policies/roof-v1.json --output "$project_root/build/berkeley-baseline-replay")
python -m worldblox.build --cache .cache --policy worldblox/data/policies/roof-v1.json \
  --output build/berkeley-revised-replay
for scene in build/berkeley-baseline-replay build/berkeley-revised-replay; do
  python -m worldblox.verify "$scene"
  python -m worldblox.street_review "$scene" --cache .cache
done
PYTHONPATH=. python "$bench/compare_routes.py" build/berkeley-baseline-replay \
  build/berkeley-revised-replay --output build/replay-route-comparison.json
```

## Terrain resolution on exposed ground

The 4.48 m terrain posts in the walking-scale build and a fixed 2.24 m grid were compared at the exact horizontal coordinates of 1,016,943 older-flight LAS ground returns. The finer grid used the same 2021 terrain interpolator. Both used the exported terrain's triangle diagonals. The pre-existing ground registration screen retained 294,128 one-meter cells across all 66 tiles. It requires direct ground measurements in both flights at the center and four neighboring cells, a primary ground gradient magnitude below 0.15, and both measured surfaces less than 0.35 m above their respective ground. The comparison left the cross-flight elevation offset intact. [Terrain measurements and source hashes](terrain-resolution.json)

| Terrain spacing | Median absolute error | 90th percentile | Closed terrain triangles |
| --- | ---: | ---: | ---: |
| 4.48 m | 6.00 cm | 12.22 cm | 271,260 |
| 2.24 m | 5.73 cm | 9.37 cm | 1,049,272 |

The finer grid reduced 90th-percentile error on all 66 tiles. These measurements cover exposed, low-slope ground and leave walking-height appearance, runtime performance, steep slopes and curb dimensions untested. The published build retains its 4.48 m spacing.

```sh
PYTHONPATH=. python research/berkeley/ground-roof-evaluation/compare_terrain.py \
  --build build/berkeley-walking-scale --cache .cache/worldblox \
  --output build/replay-terrain-resolution.json
```
