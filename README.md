# Worldblox

Worldblox turns a WGS84 rectangle into real-scale exterior meshes for Roblox Studio. The first build covers a 1,566 × 810 m rectangle around UC Berkeley, including the main campus, Greek Theatre and Memorial Stadium. Coordinates determine the boundary. Assets include every part of the agreed rectangle, including the blocks on its edges.

## Generate the Berkeley campus

From a project checkout with Python 3.12 and internet access:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m worldblox.build --policy worldblox/data/policies/roof-v1.json --output build/berkeley
python -m worldblox.verify build/berkeley
python -m worldblox.coverage build/berkeley
python -m pytest -q
```

The first build downloads public source snapshots into `.cache/`. Subsequent builds reuse them. An existing output directory is protected. Use a new path to compare builds. The build with the same cached inputs and frozen rule can be reproduced without any agent requests. Omit `--policy` to use the handwritten roof estimator. Exact future reproduction also requires the recorded source versions. The [snapshot identifiers](research/berkeley/split.json) include hashes of the OSM responses and the 2021 LiDAR snapshot manifest.

To generate another region, pass `--bounds WEST SOUTH EAST NORTH` and a fresh output path. For example:

```sh
python -m worldblox.build --bounds 36.8200 -1.2870 36.8215 -1.2855 --policy worldblox/data/policies/roof-v1.json --output build/nairobi
```

The regional frame uses X east, Y up and Z south, in meters. Tiles are 143.36 m on each full side. A building crossing an internal tile boundary belongs to a single tile. External boundary cuts clip buildings and scenery. Roads, stairs, bridges and trees use mapped features, with additional canopy peaks in mapped woods where LiDAR exists. The campus has four-band aerial photography, a measured ground surface and an independently flown reference scan. Elsewhere, the current fallback uses public surface elevations, land cover, mapped buildings and height priors. Measured campus fidelity depends on that regional evidence. [OSM attribution and ODbL](https://www.openstreetmap.org/copyright) · [USGS primary survey](https://www.fisheries.noaa.gov/inport/item/71712) · [Earlier survey](https://www.fisheries.noaa.gov/inport/item/58957) · [California NAIP](https://publish.data.ca.gov/dataset/naip-2022-4-band-60cm-california) · [Copernicus](https://registry.opendata.aws/copernicus-dem/) · [WorldCover](https://esa-worldcover.org/en/data-access) · [ETOPO](https://www.ncei.noaa.gov/products/etopo-global-relief-model)

## Open in Roblox Studio

1. Open a blank Baseplate. Choose **File → Import** and select `build/berkeley/campus.glb`.
2. Set **Scale Unit** to **Meter**. Enable **Anchored** and **Add to Workspace**. Disable **Merge Meshes** and **Upload to Roblox** for a local inspection. Use the model’s imported scene position to keep its original orientation.
3. Select the model and press **F** to frame it. The expected horizontal size is **5,593.3 × 2,893.8 studs**. Paste [the size check](scripts/studio_check.luau) in Studio’s Command Bar with the model selected. The separate `scale-28m.glb` has a known 100-stud long axis at the same scale.
4. For smaller imports, choose files in `tiles/` with **Set Pivot to Scene Origin** enabled. Keep each Model named after its file stem, select the imported Models and run the generated `place_tiles.luau` in the Command Bar. It restores the absolute tile positions relative to the campus center. [Studio importer](https://create.roblox.com/docs/studio/importer) · [Roblox units](https://create.roblox.com/docs/physics/units)

The output includes per-tile SHA-256 hashes, origin offsets and source feature IDs in `manifest.json`, source lineage in `sources.json`, mesh and roof counts in `quality.json`, and shared-edge samples in `terrain/`. To regenerate the render views and validate glTF:

```sh
blender -b -P scripts/render.py -- build/berkeley
npm install --prefix /tmp/worldblox-tools gltf-validator@2.0.0-dev.3.10
node scripts/validate_gltf.cjs build/berkeley /tmp/worldblox-tools/node_modules/gltf-validator
```

## Run the agents

Six concurrent proposals per round tune the shared roof reconstruction rule. Programs can branch on measured sample count, height spread and near-infrared vegetation fraction. The numerical grader exports and reloads a roof mesh, intersects vertical rays at withheld measurements, and scores height errors and coverage. Three rounds produce 18 model proposals, compared with 18 seeded random rules at the same geometry budget. Program selection uses western development buildings. Final grading uses disjoint eastern buildings and an older LiDAR flight. Two reviewers separately inspected a baseline render and its source evidence. Their feedback led to textured roofs, hard roof edges and restored sports-field markings. Facade registration is a separate vision stage. [Experiment records](research/berkeley/) · [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve/tree/c888f9b4c8505d3694a1ca8907b5fcbeb1e1bdb7) · [Facade derivation](worldblox/data/facades/README.md)

```sh
python -m pip install -e '.[agents]'
python -m worldblox.search --backend codex --model gpt-6.2-sol --output build/experiment
```

The Codex backend requires an available model and a signed-in Codex CLI. To use OpenRouter, set `OPENROUTER_API_KEY` in the shell or an ignored `.env` and pass `--backend openrouter --model qwen/qwen3-coder --output build/openrouter`. Use a non-resetting key with a lifetime limit of $50 or less. Berkeley generation, manual Studio inspection and public-data downloads need no model-provider key.

## What the pilot measured

| Roof program | Median absolute error | 90th percentile | Building-weighted score ↑ |
| --- | ---: | ---: | ---: |
| Handwritten | 0.280 m | 1.848 m | 0.5161 |
| Agent-selected | 0.271 m | 1.806 m | 0.5172 |
| Random-search control | 0.284 m | 1.920 m | 0.5220 |

Each row covers the same 1,113 reference points on 11 buildings with the same 11,248 graded triangles. The program with the best development score produced the lowest pooled held-out errors. Random search had the highest held-out building-weighted score. This is a small pilot. The reference measures airborne surfaces and can include vegetation or buildings that changed between flights. In a separate Arnis-Roblox comparison on the 807 points covered by both systems, median error was 3.71 m for Arnis and 0.27 m for Worldblox. The comparison includes the benefit of Worldblox's higher-resolution data. [Per-building results](research/berkeley/results.json) · [Arnis benchmark and commands](research/berkeley/arnis-run.md)

Most facades are plain exterior shells. The central east facade of South Hall has 12 distinct photo-supported windows and 171.95 m² of rectified masonry. The two photographs are from the same 2013 session. The exporter records inferred relief and unobserved sides. The class project currently produces geometry for local inspection. [Milestones and limitations](PLAN.md)
