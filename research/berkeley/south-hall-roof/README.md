# South Hall landmark roof

This pilot turns a real roof into seven material-grouped meshes in Roblox's meter import convention. Its calibrated roof sections are specific to South Hall. The transferable procedure is to register a local roof frame, read its breaks in slope from airborne returns, corroborate repeated openings in exterior views and measure the reloaded mesh against a different flight. Choosing the three roof forms and reading their measurements required visual interpretation.

## Geometry and appearance

Three stacks of rectangular level curves describe the central mansard and its lower end wings. The curves distinguish the cornice, the steep dormer-bearing sides, a change of pitch and the low upper hips. The measured cornice elevation is about 107.2 m NAVD88. The crest of the central roof is approximately 113.2 m and the highest visible rooftop objects reach about 114.9 m. The eaves overlap the mapped walls slightly to accommodate the discrepancy between the two sources.

The lower slopes carry 8 main east dormers, 7 west dormers, 4 dormers at each end and 8 smaller ox-eye lights on the wings. Each has a projecting surround, a recessed glass solid and its own roof hood. Rectangular returns define the prominent chimney breasts and rooftop housings. Cornice flashing, copper-colored caps and iron cresting define the silhouette. Bounded 2048-pixel material atlases supply slate and brick courses. The close 2013 east view also shows the tapered chimney cap, six vertical brick ribs, molding and pointed surrounds around the wing lights. Those relief features are modeled in 3D. Colors, the small iron pattern, individual shingle dimensions, trim profiles, exact wall thicknesses and flashing are inferred. [Architectural description](https://www.ischool.berkeley.edu/about/southhall) · [2020 exterior refurbishment](https://capitalstrategies.berkeley.edu/south-hall)

## Observations

The crop starts with the 231,532 original non-withheld 2021 points used for the Roofer benchmark. Its five-meter margin covers eaves outside the mapped wall. The fitted local frame is centered at longitude −122.25853637, latitude 37.87134049. Its first axis points along the east facade to the north; the second points outward to the east. We examined elevation medians in 0.15 m overhead cells and horizontal transects about 0.5 m wide. Returns at approximately 107.2 m showed the cornice datum across both wings and the central rectangle. The steep faces of the central roof reach a knee around 110.8 m; the end wings reach about 110.0 m. The change in slope and the concentrated groups rising above the roof surface determined the three bands and the placements of the chimney solids.

On the long dormer-bearing sides, height peaks and section breaks were inspected in narrow strips about 9 m east and 7.8 m west of the origin. The two short ends show four peaks apiece. Left-to-right roof ordering and the arched surrounds are independently visible in the archived exterior views. The benchmark uses the local control measurements captured in the roof module. The separate August 2018 HOUYIMIN exterior photograph was reserved from these modeling decisions. [2021 USGS survey](https://www.fisheries.noaa.gov/inport/item/71712) · [Roofer crop](../roofer/README.md) · [CC0 2013 east view A](https://commons.wikimedia.org/wiki/File:South_Hall_-_University_of_California,_Berkeley_-_DSC04885.JPG) · [CC0 2013 east view B](https://commons.wikimedia.org/wiki/File:South_Hall_-_University_of_California,_Berkeley_-_DSC04888.JPG) · [Archived west elevation, p. 14](https://cshe.berkeley.edu/sites/default/files/chronicle_number_1_copy.pdf#page=14)

## Independent height check

The script reloads its exported GLB and intersects upward-facing triangles at the original 121 earlier-flight reference positions. The table uses the 120 positions all three meshes cover. The earlier flight may see vegetation or roof features changed between surveys. This measures height at sampled positions. Image-space alignment, color and the exact depth of ornamental details require other checks. [Reference protocol](../ground-roof-evaluation/README.md) · [Earlier survey](https://www.fisheries.noaa.gov/inport/item/58957)

| Model | Coverage | Median absolute error | 90th percentile | Mean absolute error |
| --- | ---: | ---: | ---: | ---: |
| Original campus | 121/121 | 0.436 m | 1.375 m | 0.753 m |
| Native Roofer | 120/121 | 0.133 m | 1.732 m | 0.600 m |
| Landmark roof | 121/121 | 0.150 m | 1.081 m | 0.473 m |

The complete ornamented roof has 28,764 triangles over seven groups. The largest group contains 11,144 triangles; it holds the modeled iron cresting. The campus and native Roofer benchmarks use much simpler roof and wall shells. Their error comparison has no equal-detail-budget control.

From the project root with the Berkeley OSM cache and Python environment:

```sh
PYTHONPATH=. python research/berkeley/south-hall-roof/check.py --out build/south-hall-roof-study
python -m pytest -q tests/test_south_hall_roof.py
```

The output includes the standalone GLB, its origin translation, the results and per-position heights. The focused tests reload material groups, weld UV and normal seams to check closed solids, count individual dormer panes in the expected banks, and intersect the exported slate roof and its eave.
