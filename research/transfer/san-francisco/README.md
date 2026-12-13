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

### Use Jev for buildings with missing map use

The optional Jev path assigns a provisional exterior family when the San Francisco map rules reach an untyped building. It sends sanitized building-use tags, district, map height or a flagged default, and a footprint centered on its own origin. It keeps mapped use, dated buildings and mapped material authoritative. The returned use selects a compatible family in the existing district profile. On abstention, an unsupported family, exhausted calls, a missing key or an API failure, the compiler uses its existing rules. A building's geometry and mapped position still come from the usual sources.

Set `TYPESAFE_API_KEY` in your environment for new requests. Use the research environment for the existing city runner, including Fiona. From the repository root, this command allows at most four live requests for missing cached decisions:

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/sf-jev-example \
  --city-profile worldblox/data/cities/san-francisco-north-beach.json \
  --cache .cache --streetscape --jev-max-calls 4
```

Use `--jev-max-calls 0` with a fresh output directory to replay cached decisions offline. Omit the option to use only the original rules. The request uses TypeSafe's System One Choice API, model `jev-1.14.0`, and the checked-in `jev-placement.json` question. The request hash covers the model, question and map state. It treats object-key order, equivalent polygon ring order, and a polygon wrapped as a one-part multipolygon consistently. Each queried building's record in `Generation evidence.json` includes the decision status, request hash and whether the profile applied it. A recorded answer includes all five choice probabilities, the selected class, separate confidence and the returned model identifier. [TypeSafe API](https://docs.typesafe.ai/api/system-one) · [Choice format](https://docs.typesafe.ai/primitives/choice)

To replay the team’s Washington Square run, download the [building-use evidence archive](https://worldblox-cs180.mohammedamin4973.chatgpt.site/assets/worldblox-jev-building-use.zip) and extract it as shown below. Inputs contain `case_id` and the map-state fields. Responses contain that same `case_id` and the original API object under `response`. The importer checks the recorded question, model, choice distribution and complete case set before writing the cache.

```sh
curl -fL -o /tmp/worldblox-jev.zip https://worldblox-cs180.mohammedamin4973.chatgpt.site/assets/worldblox-jev-building-use.zip
mkdir -p .cache/jev-study
unzip -o /tmp/worldblox-jev.zip -d .cache/jev-study
python research/berkeley/accuracy-pilot/jev_building_use.py \
  .cache/jev-study/pilot/blinded-inputs.jsonl .cache/jev-study/pilot/placement-responses.jsonl \
  .cache/jev-study/questions/placement.json .cache/jev-building-use
```

For the same geographic selection as the replay, pass the citywide profile and the Washington Square district bounds:

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/sf-jev-washington-square \
  --city-profile worldblox/data/cities/san-francisco.json \
  --bounds -122.41377645200164 37.79963677747914 -122.40651248025175 37.80540295212497 \
  --cache .cache --streetscape --generation-only --jev-max-calls 0
```

The 25-tile North Beach reference packed 1,080 building features, 599,650 triangles, 73 textures and 24,028 facade placements. The compiler cut 23,986 recessed openings. The generation-only replay matched the native chunks, textures, placements and camera. Building-level accuracy still depends on source coverage. A repeated mapped ID at a district boundary can identify a clipped piece of the same source building.

The production grid puts Washington Square in district `x16_z6`. That rectangle differs from the standalone North Beach reference. A second native build used the shared map-only facade profile on that exact grid district. Its 1,146 building feature IDs, source geometry, terrain and cameras matched the San Francisco run. The SF profile changed the assigned family for six features. The shared run cut 25,368 openings and the SF run cut 25,385. Both fitted the same 3,912 walls and had zero unsupported placements. These figures measure the effect of the profile on generated geometry. The reference photos do not locate each individual window.

The offline release includes a geographic file index, original compiler receipts and a clean-checkout replay overlay. [Open a city district or reproduce the collection](DETAILED-STORAGE.md).

## Earlier experiment

The lighter `build_city.py` experiment used a separate compact runtime, parcel-use enrichment and four custom landmarks. Its receipts and images are separate. Use `detailed_city.py` for the original native workflow described here.
