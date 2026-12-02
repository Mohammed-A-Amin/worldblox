# South Hall native Roofer benchmark

This experiment runs the official Roofer CLI twice on the same South Hall footprint and 2021 survey returns. The difference between the runs is the LAS building classification. Both run in an isolated output directory. [Roofer release v1.0.0](https://github.com/3DBAG/roofer/releases/tag/v1.0.0) · [Upstream input requirements](https://innovation.3dbag.nl/roofer/data_requirements.html)

From the repository root, use the Worldblox Python 3.12 environment, the Berkeley survey cache and the manifest from a completed Berkeley build. Download the native 1.0.0 release for your platform, verify its archive checksum against the release and extract it. Pass the executable inside its bundle to the runner. The tested macOS arm64 archive has SHA-256 `a157661dcc410584940a77fc03f39edee083f5cd2e7b4ac5814a32099f6abc18`. Its executable requires `chmod u+x path/to/bundle/bin/roofer` after extraction. The runner locates the bundled GDAL and PROJ data automatically.

```sh
python -m research.berkeley.roofer.run \
  --roofer /path/to/bundle/bin/roofer \
  --cache .cache --campus build/berkeley/manifest.json \
  --output build/roofer-south-hall-local

PYTHONPATH=. python research/berkeley/ground-roof-evaluation/compare_roofer.py \
  --worldblox build/berkeley-walking-scale \
  --roofer-dir build/roofer-south-hall-local \
  --out build/roofer-south-hall-local/score
```

The output retains the projected footprint, both LAZ inputs, both native CityJSONSequences, native logs, `run.json` and `south-hall-roofer.glb`. The runner requires a fresh output directory. It checks the OSM and primary LiDAR snapshot identifiers against the frozen Berkeley split. Horizontal coordinates in the native files use UTM zone 10N, EPSG:32610. Survey elevations retain NAVD88 meters. The GLB uses the selected campus manifest's origin and Worldblox east/up/south axes. Roofer's scratch LAS creation year is separate from the 2021 acquisition year. [OSM South Hall footprint](https://www.openstreetmap.org/way/24024509) · [Primary survey](https://www.fisheries.noaa.gov/inport/item/71712) · [Aerial imagery](https://publish.data.ca.gov/dataset/naip-2022-4-band-60cm-california)

## Observed results

The five-meter crop contained 231,532 non-withheld points from 31 cached EPT nodes, including 225,604 unclassified and 5,928 ground points. With the original labels, Roofer reported `rf_extrusion_mode=skip` and returned a LoD0 footprint. Its exit status was zero. Supplying class 6 for 109,965 original single returns inside the footprint, more than 2.5 m above ground with aerial NDVI below 0.28, produced a LoD2.2 solid. This screening can retain canopy or exclude roof points.

The native program detected 42 planes and 10 ridgelines, then exported 22 roof surfaces, 116 wall surfaces and one ground surface. The resulting GLB has 434 triangles and spans 27.919 × 21.325 × 48.182 m along its X, Y and Z axes. The shell represents roof and wall geometry. The independent earlier flight yielded 120 paired hits for 121 eligible cells. Roofer's median absolute height discrepancy was 0.133 m versus 0.436 m for Worldblox. The 90th-percentile discrepancies were 1.732 m and 1.375 m. These results cover one building. [Paired measurements](../ground-roof-evaluation/paired-results.json)

On a clean rerun the 434 triangles, bounds, input counts and 120 paired hits reproduced. The largest change among the reported height-error metrics was less than 0.000004 m. The native vertex order differed across runs, so each run records its own GLB digest.

## Campus-wide comparison

[Full campus results, controls, and regeneration commands](campus-results.md) cover all 400 mapped features, four native runs, fusion with the original textured topology, failure-aware selectors, a second-city transfer and the compositor's physical output.
