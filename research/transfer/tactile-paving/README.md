# Tactile warning surfaces at mapped curb endpoints

The input is a tile export and its pinned OpenStreetMap responses. The experiment selects the tile with the most eligible curb endpoints at least 3 m from a tile edge, before examining paving support. The node must have affirmative tactile paving, a lowered or flush curb, and exactly one qualifying crossing direction. A crossing endpoint provides the anchor, and its first segment establishes the direction toward the street. Bias the panel center 31 cm behind the mapped curb. Unknown appearance, dimensions, footprint extent, warning pattern and exact approach geometry remain estimates.

An experimental 1.20 × 0.60 m panel with truncated domes uses 231 existing paving samples to reject missing or irregular support. The test accepts at most 1.5 mm deviation from a local plane and at most 12 percent grade. These are pilot assumptions. Other countries and settings may use linear bars, differently oriented patterns or different panel dimensions. No accessibility compliance or surveyed panel fidelity was established.

| Region and tile | Eligible endpoints | Incomplete support | Nonplanar | Too steep | Retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berkeley r00_c01 | 11 | 5 | 5 | 0 | 1 |
| Oakland r03_c03 | 10 | 7 | 2 | 1 | 0 |

The Berkeley reload intercepted all 200 dome centers at 6.55–7.62 mm above the compiled pavement. The nominal top is 7 mm. The comparison uses the same local GLB, 1.58 m camera elevation, lighting and lens in both renders. Berkeley lacks an independent site measurement of the panel. Oakland yielded no positive transfer.

![Matched Berkeley street-height views](comparison.jpg)

Run from the repository root with the project Python environment:

```sh
PYTHONPATH=. python research/transfer/tactile-paving/trial.py build/*junctions-cutbase* build/berkeley-tactile-pilot
PYTHONPATH=. python research/transfer/tactile-paving/trial.py build/oakland-irregular-roof-creases build/oakland-tactile-pilot
blender -b -P research/berkeley/walking-detail/render.py -- build/berkeley-tactile-pilot/before build/berkeley-tactile-pilot/after
```

## Segmented approach on the same two tiles

Run the same command with `--segmented` and a fresh output directory. The candidate fits eight rigid 30 cm square tiles with 1 mm joints. Each tile uses the rigid trial's support and grade thresholds. Neighboring fits must agree within 1.5 mm at shared support probes. Tile dimensions, material and pattern remain inferred. This rule can follow gentle bends in a continuous approach while rejecting missing paving.

| Frozen source tile | Rigid | Segmented | Incomplete support | Nonplanar support | Steep support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berkeley r00_c01 | 1/11 | 3/11 | 5 | 3 | 0 |
| Oakland r03_c03 | 0/10 | 1/10 | 7 | 1 | 1 |

All 800 dome centers in the four retained panels intersected the reloaded geometry 5.82–7.72 mm above exported paving. The largest difference between adjacent fitted planes at a common probe was 1.32 mm. Repeating the rigid control reproduced both regions' initial accepted node IDs and rejection counts. The source for Berkeley still contains visually irregular paving outside the sampled panel. This trial covers one tile per region, assembly only, with no independent on-site geometry reference or Studio import.

![Street-height comparison at a newly retained Berkeley curb and an Oakland curb](segmented-comparison.jpg)

### P94 · Join the sidewalk to its crossing

Every previously incomplete approach in the two frozen tiles had a mapped concrete sidewalk ending at an asphalt foot crossing. The old buffers each ended perpendicular to their own direction, leaving small triangular gaps at bends. The shared map compiler now extends the sidewalk through the missing sector using its existing round bend construction. It requires an unbranched connection, a lowered or flush curb, equal modeled widths and matching ground levels. The block uses the sidewalk material. Curb radius and physical sidewalk width remain estimates.

Across the full exports, curb_grade.py places 231 vertical probes over a 1.2 × 0.6 m approach immediately behind each qualifying point. It checks sites at least one metre inside a tile boundary and reads the exported pavement surfaces. Berkeley improved from 36 to 63 fully covered approaches out of 73, Oakland from 27 to 61 out of 66. The new surfaces recovered 610 and 893 sampled positions respectively, with zero previously covered positions lost. The original panel pilot's substrate check no longer rejected any of its 21 approaches for incomplete paving. Seven of 11 Berkeley and six of 10 Oakland sites supported the segmented panel; the rest failed its grade or planarity checks.

Oakland used a fresh control with the new transition disabled via curb_control.py. Berkeley used the preceding combined-build base. Building setbacks are applied after the base export. These are geometric continuity and support measurements, with no independent measurement of the built curb boundary. [Berkeley probes](curb-grade-berkeley.json) · [Oakland probes](curb-grade-oakland.json) · [Berkeley panel checks](berkeley-joined-panels.json) · [Oakland panel checks](oakland-joined-panels.json)
