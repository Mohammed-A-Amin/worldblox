# Surveyed crossings in the Berkeley native build

The native replay uses the same map and survey geometry as the original streetscape. It fits the Sather Road Bridge and Wickson Road decks before the normal tile mesher generates paving. It seats the surveyed Sather Gate piers on the resulting assembled surfaces and retains their native collision geometry.

The bridge fitter uses classified bridge returns from the 2021 Alameda County survey to estimate slope and width. The route joins taper to the fitted deck plane within 4 m of each mapped endpoint. The separately mapped Wickson sidewalk and roadway identify one physical deck. Their survey fits have compatible grade and footprint, so the road owns the combined deck and both paths retain their approach geometry. Four rail runs follow measured positions. Thickness, finishes, post spacing and the exact gate ornament are inferred. The gate model covers the central span and piers.

The replay expects `sather-bridge-survey`, `wickson-road-survey`, `wickson-sidewalk-survey` and `sather-gate-survey` under the selected local evidence root. Both Wickson inputs are needed to apply its combined deck. The fitted crossing and gate receipts report any missing crops. The source frames, extraction recipes and evaluation history are in the [trial ledger](../../TRIALS.md#additional-static-exterior-coverage), [bridge extraction](../../transfer/bridge-decks/survey.py) and [gate extraction](../../transfer/mapped-gates/examine.py).

Run the paired grade against the actual packaged `.rbxlx` geometry from the repo root.

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/grade_native_crossings.py \
  build/berkeley-native-p516 build/berkeley-campus-detail/refined build \
  build/berkeley-campus-detail/refined-crossing-grade.json
```

The Sather comparison samples independent older survey cells, raised paving at three sections and grade changes through the mapped approach. Wickson probes follow both mapped lanes and their bends. Gate checks measure older survey distance and portal headroom in the packed scene. The gate comparison uses structural meshes in the surrounding area. It excludes the reusable facade kit instances. These are offline geometry measurements.

## Covered halls

The original native Hildebrand passage already clears both probe heights at all 118 sampled points on way `w1034049275`. The original Evans perimeter walk on way `w1365665765` is blocked at all 424 sampled points. It needs a fitted walking floor as well as an opening in the wall. A local Evans trial applied the historical P131 lower-floor cut to the current collision shell. It cleared all 4,356 archived probe positions. Restationing both heights on the current native paving and terrain left 170 of 848 blocked, down from 848. The 677 sampled overhead heights agreed within 0.2 micrometres. Using the recovered shell floor as the walking surface cleared those 170 probes. Its largest adjacent height change was 39.5 cm, so the tested combination still needs a continuous approach fit. The complete Evans replay remains a research trial.

## Trees near paths

The same native build uses 2021 LiDAR and NAIP near-infrared data to place additional tree crowns. Overhangs are admitted where the observed canopy clears the surrounding pedestrian surface. The independent offline grade reopens the final meshes and reports held-out flight support, changes at existing mapped tree centers and minimum sampled clearance over packed ground and paving.

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/grade_native_canopy.py \
  build/berkeley-native-p516 build/berkeley-campus-detail/refined \
  build/berkeley-campus-detail/refined-canopy-grade.json
```

## Paired readback

Across 453 older Sather deck cells, mean vertical walking-surface error fell from 0.778 m to 0.090 m. Paving within 25 cm rose from 0 to 453 cells. The largest sampled change in height across the three Sather lanes fell from 40.0 cm to 6.3 cm. One nearby south approach sample is 2.94 cm below the terrain. The fitted gate reduces the median error at 34 older returns from 5.43 m to 0.113 m, with 28 returns within 25 cm and no obstruction in the 21 head-height portal rays.

The first Wickson package exposed a native collision omission on timber paving. The corrected compiler assigns a separate role to surveyed timber deck and approach surfaces while keeping their original color. A targeted native package confirmed one collidable timber deck chunk and two ordinary wood chunks. The largest sampled vertical changes were 3.50 cm on the roadway and 1.54 cm on the sidewalk.

The final surveyed-tree readback found all 266 added crown centers. Both builds hit 187 of 188 mapped tree centers. The older survey and NIR support 4,212 of the 5,167 newly covered cells with older elevation data. The lowest measured new overhang was 3.24 m above the packed path across 213 probes.

## Campus route inventory

The route ledger samples all mapped roads, stairs and bridges that enter the grid. Each source way keeps its own count of native walkable surface hits, terrain hits and positions where paving sits more than 2 cm below the terrain. A sample can hit an adjacent surface at overlapping paths. The ledger records export coverage with map IDs for investigation. The bridge and gate audits above use independent survey measurements.

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/audit_native_routes.py \
  build/berkeley-campus-detail/refined build/berkeley-campus-detail/refined-route-audit.json
```
