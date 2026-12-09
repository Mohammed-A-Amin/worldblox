# Generating San Francisco with Worldblox Native

The city build uses Rohit's Python city-profile compiler and Roblox native MeshPart packager. North Beach is the measured reference. The county job uses the same command on the rest of San Francisco. No Studio session is needed to generate or verify the files.

## What goes into a district

1. Select land from the Census county land faces, plus cells crossed by mapped buildings and transport infrastructure in county waters. Partition the selection into adjoining 640 m working districts in one east/up/south frame. The exterior districts are rectangular and can include neighboring context. A district is further divided into the compiler's standard tiles.
2. Load a frozen OpenStreetMap snapshot with the stock map parser. It resolves multipolygons, groups building parts, and reads roads, pedestrian connections and entrances. The ordinary global survey adapter reads Copernicus elevation and ESA WorldCover. NOAA ETOPO supplies the fallback where applicable. The offline adapter reads the original provider GeoTIFFs locally.
3. Run the existing roof, shell, ground and streetscape passes. The San Francisco profile uses the repo's supported facade families. Building tags, dimensions, the street-facing wall and stable seeds select and fit the kits. The compiler adds actual trim and window geometry, cuts supported recesses, and fits storefronts. The reference photos guide the family mix. They do not identify every real window.
4. The existing packager writes the original native geometry, material images, reusable kit meshes and placement transforms to a local Roblox place. In an unbuilt district the generation-only option saves an overview. The city job archives each XML place losslessly. The index records its digest, geographic bounds, and placement in the common frame at 0.28 m/stud.

[Original native workflow](../studio-benchmark/native-parity/README.md) · [City runner](../../berkeley/accuracy-pilot/rebuild_campus.py) · [San Francisco profile](../../../worldblox/data/cities/san-francisco.json) · [Photo sources and splits](facade-photos.json)

## Replay

Use Python 3.12, the repository dependencies, Fiona, Python osmium, the osmium CLI and the zstd CLI. Run these commands from the repository root with the virtual environment active.

```sh
python -m pip install -e '.[test]' fiona osmium
export PYTHONPATH=.
python research/transfer/san-francisco/city_sources.py .cache/san-francisco --osmium osmium
python research/transfer/san-francisco/district_sources.py
python research/transfer/san-francisco/detailed_city.py build/san-francisco-detailed --workers 6
```

The official land mask and dated OSM extract come from the first preparation step. The second builds the primitive index and freezes the elevation and land-cover rasters. See the source module for the exact provider URLs. Each completed district has the original generator receipt, a source manifest, the list of building IDs and a restorable native place. The useful output paths are `build/san-francisco-detailed/index.json` and `build/san-francisco-detailed/districts/<id>/place.rbxlx.zst`.

To reproduce North Beach as one directly openable place using the standalone repo command:

```sh
python research/berkeley/accuracy-pilot/rebuild_campus.py build/sf-north-beach-replay \
  --city-profile worldblox/data/cities/san-francisco-north-beach.json --streetscape
```

The 25-tile North Beach reference packed 1,080 building features, 599,650 triangles, 73 textures and 24,028 facade placements. The compiler cut 23,986 recessed openings. The generation-only replay matched the native chunks, textures, placements and camera. Building-level accuracy still depends on source coverage. A repeated mapped ID at a district boundary can identify a clipped piece of the same source building.

The production grid puts Washington Square in district `x16_z6`. That rectangle differs from the standalone North Beach reference. A second native build used the shared map-only facade profile on that exact grid district. Its 1,146 building feature IDs, source geometry, terrain and cameras matched the San Francisco run. The SF profile changed the assigned family for six features. The shared run cut 25,368 openings and the SF run cut 25,385. Both fitted the same 3,912 walls and had zero unsupported placements. These figures measure the effect of the profile on generated geometry. The reference photos do not locate each individual window.

The offline release includes a geographic file index, original compiler receipts and a clean-checkout replay overlay. [Open a city district or reproduce the collection](DETAILED-STORAGE.md).

## Earlier experiment

The lighter `build_city.py` experiment used a separate compact runtime, parcel-use enrichment and four custom landmarks. Its receipts and images are separate. Use `detailed_city.py` for the original native workflow described here.
