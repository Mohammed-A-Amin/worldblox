# Covered walking routes in the campus assembly

## P124 map and mesh screen

Intersect mapped pedestrian centerlines with building footprints inset by 12 cm. Sample the exported ground and paving beneath those positions and probe named building shells at 1.10 m and 1.65 m above the estimated walking surface. The full Berkeley grid returned 141 intervals and 6,455 positions. At 4,884 positions both probes were inside the shell. This count includes upper-floor and roof paths for which a ground-based height is inappropriate. It describes candidate conflicts and is not a count of impassable routes. The longest continuous candidate was the explicitly covered 169.4 m closed footpath around Evans Hall. Two ordinary ground-level footways share mapped vertices with it and extend beyond the footprint. [All intervals, map tags and readings](campus.json)

## P125–128 Evans Hall

P125 tests a closed ground-level covered route inside one building shell and near the footprint perimeter. Its terrain-following cut created a mostly dark tunnel in the fixed camera. The first experiment recognized an approach at a terminal vertex; P126 also recognized an approach joining at an intermediate mapped vertex. For each side, P126 searched for low returns at least 45 cm inside the upper footprint, upper-facade returns and sparse body-height echoes. Eight qualifying intervals totalled 36.8 m. All eight have an open horizontal ray at their midpoint in the exported mesh. Their boundaries and ceiling height are procedural estimates. The model does not establish that each interval is a complete architectural bay.

P127 fits local horizontal landing patches near the covered route, where the base terrain passes as much as roughly 1.6 m below observed eastern corner paving. In leave-one-source-strip-out checks on primary-flight low returns, mean absolute height error fell from 0.411 m to 0.014 m. Those checks evaluate the floor predictor. The older flight provided no near-floor returns in the route grade. P128 raises the cut floor to its fitted elevation where a measured landing sits above local terrain. At 1,381 returned shell-floor rays from 1,412 near-surface primary references, error improved from 0.129 m to 0.104 m. This latter comparison reuses the construction flight and tests export behavior. The readback does not include the overlaid pavement or terrain.

The ring originally occupied all 4,356 body probes at three lateral offsets and three heights. P127 leaves three occupied relative to its predicted floor. P128 leaves six relative to its raised-floor prediction. Both mapped approaches cleared all 144 probes. The package has only been tested as a campus GLB preview. Actual ceiling elevations, apertures along the unobserved portions, remaining impingements, full composed floor continuity and Roblox walking collision remain open. [Initial tunnel](ring-grade.json) · [Openings](bays-grade.json) · [Measured level](floor-grade.json) · [Raised floor](sill-grade.json)

Run with the project interpreter and pinned input caches. Choose a fresh output folder. P125's original terminal-vertex link selection has been superseded in the shared script.

```sh
PYTHONPATH=. python research/transfer/walkway-obstructions/audit.py build/berkeley-seating-confined research/transfer/walkway-obstructions/campus.json
PYTHONPATH=.:research/transfer/return-roofs python research/transfer/walkway-obstructions/ring_trial.py build/berkeley-seating-confined build/berkeley-covered-sill research/transfer/walkway-obstructions/sill-grade.json CA_AlamedaCo_3_2021 USGS_LPC_CA_NoCAL_Wildfires_B5b_2018 --open-bays --measured-floor --raised-sill
```

## P129–131 composed walking height and packaged readback

A repeat of P128 confirmed six predicted-height intersections. Three belonged to P127. All six cleared when probes were anchored on the actual ground, paving or shell floor beneath them. P129 tightened the floor sampling grid from 4 m to 1 m. This removed all predicted-height intersections too, but 27 neighboring floor readings still differed by more than 20 cm. P130 carried measured raised landings along the ring with a maximum inferred descent of 12%. Its hard 20 m cutoff produced a 0.80 m change, so that version was rejected. P131 removed the cutoff and limited the inferred continuation using lower observed patches. The 12% prior controls only the carried elevation contribution; existing terrain can be steeper. [4 m control](grid-4.json) · [1 m control](grid-1.json) · [Rejected cutoff](carried-grade.json) · [Continuous candidate](continuous-grade.json)

In the full tile package, all 1,452 sampled walking positions along the ring and 48 along its two access paths had a supporting surface. None of the 4,500 body probes (three heights at each position) intersected the Evans Hall shell. The smallest measured ring headroom was 2.58 m. The one remaining coarse height change was a 29.1 cm descent over 74.2 cm at an outer corner. Sixteen samples on that segment showed a maximum 1.94 cm change per 4.95 cm interval, consistent with a steep grade. The two exterior mouths had maximum across-boundary changes of 1.05 and 2.06 cm across a 16 cm span. These measurements check ground, paving, the host building and overhead clearance. They do not simulate a Roblox avatar or validate real-world accessibility. [Packaged probes and corner resampling](packed-readback.json) · [Packaged portals](packed-portals.json)

The Evans Hall source of truth remains sparse under the structure. The inferred floor transition and 2.65 m construction clearance have no independent full-loop survey. The Cambridge, Oakland and Nairobi test boxes did not contain another eligible closed covered path, so they supply no positive transfer result. [Transfer screen](ring-transfer.json)

```sh
PYTHONPATH=.:research/transfer/return-roofs python research/transfer/walkway-obstructions/ring_trial.py build/berkeley-seating-confined build/berkeley-ring-continuous research/transfer/walkway-obstructions/continuous-grade.json CA_AlamedaCo_3_2021 USGS_LPC_CA_NoCAL_Wildfires_B5b_2018 --open-bays --measured-floor --raised-sill --spacing 1 --carry --continuous
PYTHONPATH=.:research/berkeley/wall-observability python research/transfer/grandstands/package.py build/berkeley-seating-confined build/berkeley-ring-continuous research/transfer/walkway-obstructions/continuous-grade.json build/berkeley-ring-continuous-tiles --covered-ring
PYTHONPATH=. python research/transfer/walkway-obstructions/packed_walk.py build/berkeley-ring-continuous-tiles build/berkeley-ring-continuous research/transfer/walkway-obstructions/continuous-grade.json research/transfer/walkway-obstructions/packed-readback.json
```
