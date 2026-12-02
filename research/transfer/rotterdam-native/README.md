# A local raw-laser roof fit versus Rotterdam's supplied buildings

**Keep the supplied 3DBAG LoD2.2 roofs on this block.** Running native Roofer on Dutch classified laser returns reproduced nearly the same roof heights. Against the older AHN4 survey, the worst individual change in p90 disagreement was 4.3 cm. The construction-only rule retained all supplied roofs, using zero site-specific overrides. The experiment covers one historically reviewed city block on a different continent from Berkeley. [Frozen protocol](protocol.md) · [Per-building results](results.json)

| Source used for the exported roof | Mean roof p90 error | Roofs improved / worsened by >5 cm versus supplied | Roof triangles | Independent ray hits |
| --- | ---: | ---: | ---: | ---: |
| Supplied 3DBAG LoD2.2 | 0.401 m | 0 / 0 | 304 | 3,476 |
| Flat, at AHN5 DSM median | 2.012 m | 0 / 16 | 304 | 3,476 |
| Native raw AHN5 fit with fallback | 0.409 m | 0 / 0 | 295 | 3,476 |
| Frozen 5 cm construction gate | 0.401 m | 0 / 0 | 304 | 3,476 |

The test submitted all 17 complete BAG building footprints returned by the original Delfshaven query. Every supplied parent identified AHN5 and source year 2022. Sixteen native outputs were closed, positive-volume solids. One parent had no native LoD2.2 solid, retained its supplied shell and had no measurable interior under the protocol. Of 3,493 eligible earlier DSM cells within one metre-trimmed source footprints, all four methods could be scored at the same 3,476 sites in the other 16 buildings. The table assigns equal weight to each of those buildings. The previous raster-refit trial used an inset of the supplied roof projection. This trial uses the source LoD0 footprint, which changes the exact set of comparison rays. [Every parent and its fallback](results.json) · [Earlier raster-fit comparison](../rotterdam/roof-transfer.json)

### What went into the experiment

The input is **individual measured laser points**, including return numbers and building/ground classifications, from TU Delft's GeoTiles AHN5 subtile 37HN1_06. GeoTiles adds aerial color. We fed the delivered XYZ and classification directly to native Roofer. The 184 MiB source contains 24,098,480 points. The compact build crop contained 82,122 non-withheld points, including 31,073 building returns and 20,595 ground returns. The source LoD0 plans locate the buildings. The 3DBAG roof vertices, raster heights and RGB values do not enter the raw solver's reconstruction. All models retain their RD New/NAP metre coordinates through glTF conversion. [Point subunit and product provenance](https://geotiles.citg.tudelft.nl/tiles/html/37HN1.html) · [Original point tile](https://geotiles.citg.tudelft.nl/AHN5_T/37HN1_06.LAZ) · [Native reconstruction method](https://innovation.3dbag.nl/roofer/reconstruct_params.html)

The independent grading product is the 0.5 m AHN4 surface raster for sheet 37HN1. The entire published raw GPS-time interval for the preceding AHN4 subtile is disjoint from the points in our reconstruction, while the measured crop is inside the reported AHN5 interval. The supplied 3DBAG release documents its construction source per feature and may inspect historical acquisitions when selecting a source. Thus the native fit and the supplied roof share the AHN5 acquisition family and an algorithm family. The separately acquired AHN4 raster tests their relationship to an earlier surface; equipment, vegetation and renovations can affect that result. [Acquisition checks and metadata hashes](acquisitions.json) · [AHN4 source subtile metadata](https://geotiles.citg.tudelft.nl/AHN4_T/37HN1_06.txt) · [AHN5 source subtile metadata](https://geotiles.citg.tudelft.nl/AHN5_T/37HN1_06.txt) · [AHN product definitions](https://www.ahn.nl/dataroom)

The transferable decision in this trial is whether to replace an available roof when a second fit improves construction p90 by more than 5 cm and retains at least 98% coverage over at least 20 sites. All 17 retained the supplied model. Running the native compiler took 0.56 s, and the full local construction stage took 3.31 s with cached inputs. The 16 accepted solids contained 916 triangles across roofs, walls and floors. All had positive-volume closed geometry and passed the Khronos validator with zero errors or warnings. Wall appearance and a textured assembled scene were outside this test. The eight-label Berkeley checkpoint was trained against interpolated Worldblox shells and construction returns screened with aerial imagery. Dutch supplied planar candidates and native classified returns change those predictor definitions, so transfer of that model remains untested here. [Per-solid validation](validation.json) · [Method and scoring code](replay.py)

### Reproduce

Use the cached Delfshaven source CityJSON, Worldblox supplied/flat comparison GLBs and checked AHN4/AHN5 DSM products from the earlier Dutch study. From the repository root, set a fresh output directory. Construction pins the source point-tile bytes and Roofer 1.0.0 binary to the recorded hashes. Source URL and license are embedded in the native GLBs. The grader verifies the previous supplied/flat outputs and saves its construction gate choices before it opens the older DSM. [Dutch source retrieval and prior build commands](../rotterdam/README.md) · [Native Roofer release](https://github.com/3DBAG/roofer/releases/tag/v1.0.0)

```sh
out=build/rotterdam-native-replay
export PYTHONPATH=.
mkdir -p build/rotterdam-native-source
curl -fLsS https://geotiles.citg.tudelft.nl/AHN5_T/37HN1_06.LAZ -o build/rotterdam-native-source/37HN1_06.LAZ
python research/transfer/rotterdam-native/replay.py construct --output "$out" --binary /tmp/worldblox-roofer-1.0.0/bin/roofer
python research/transfer/rotterdam-native/replay.py grade --output "$out" --report "$out/results.json"
node research/transfer/rotterdam-native/audit.cjs "$out" /tmp/worldblox-tools/node_modules/gltf-validator "$out/validation.json"
```

### A second block selected before scoring

We then fixed a 90 × 90 m query about 210 m north of the first block. The provider returned 15 complete parents, including 13 whose supplied geometry used AHN5, one using AHN4 and one using AHN3. All 15 ran through the solver. Eleven produced closed valid LoD2.2 solids, nine of them within the AHN5 comparison group. All 13 eligible parents had sufficient independent coverage, across 5,318 common AHN4 sites. The 3DBAG response advertised 29 indexed objects, returned 30 distinct CityObjects across 15 full parent groups and had no next page. An explicit offset-15 check returned only previously seen objects. [Frozen second-block choice](second-protocol.md) · [Per-building results and exclusions](second-results.json)

| Same frozen method on second block | Mean roof p90 | Roofs improved / worsened by >5 cm | Roof triangles | Independent hits |
| --- | ---: | ---: | ---: | ---: |
| Supplied 3DBAG LoD2.2 | 0.3710 m | 0 / 0 | 564 | 5,318 |
| Flat at AHN5 median | 2.1620 m | 0 / 12 | 564 | 5,318 |
| Valid native solids with fallback | 0.3901 m | 0 / 1 | 590 | 5,318 |
| Frozen 5 cm construction gate | 0.3698 m | 0 / 0 | 567 | 5,318 |

The one gated substitution gained 1.6 cm on the independent flight. Using all valid native candidates worsened one roof by 20.5 cm. All 11 accepted solids passed Khronos validation and their 1,232 combined roof/wall/floor triangles had positive area. The entire crop contained 523,112 actual point returns, including 147,410 class-6 building returns. Local preprocessing, fitting and export took 4.29 s, including 1.46 s for native solver execution. This second block supports keeping the existing supplied roof in this data regime. The numerical 1.3 mm change in the gate's mean is smaller than the measurement uncertainty and gives little basis for spending individual agent reviews here. [Validation receipt](second-validation.json) · [Public query](https://api.3dbag.nl/collections/pand/items?bbox=90400,436075,90490,436165&limit=100)

The separate second run of native Roofer on the *first* block produced identical coverage and choices but byte-identical GLBs for only 3/16 accepted solids. The maximum change in any roof's measured p90 was 0.48 mm and the mean went from 0.409178 m to 0.409183 m. Save the original GLB hashes for exact comparisons across experiments. [Two-run audit](solver-replay.json)

```sh
region=build/rotterdam-native-second-source
out=build/rotterdam-native-second-replay
mkdir -p "$region"
curl -fLsS 'https://api.3dbag.nl/collections/pand/items?bbox=90400,436075,90490,436165&limit=100' -o "$region/rotterdam.json"
python research/transfer/rotterdam-native/prepare_second.py "$region"
python research/transfer/rotterdam-native/replay.py construct --region "$region" --output "$out"
python research/transfer/rotterdam-native/replay.py grade --region "$region" --output "$out" --report "$out/results.json"
node research/transfer/rotterdam-native/audit.cjs "$out" /tmp/worldblox-tools/node_modules/gltf-validator "$out/validation.json"
```
