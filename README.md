# Worldblox

Worldblox turns a WGS84 rectangle into real-scale exterior meshes for Roblox Studio. The first build covers a 1,566 × 810 m rectangle around UC Berkeley, including the main campus, Greek Theatre and Memorial Stadium. Coordinates determine the boundary. Assets include every part of the agreed rectangle, including the blocks on its edges.

[Live CS180 report](https://worldblox-cs180.vercel.app/) · [Edit and deploy the report](report/README.md) · [Submission PDF](report/Worldblox-Team-52.pdf)

[Teammate handoff](HANDOFF.md) · [Progress report and visual comparisons](WORLDBLOX.md) · [Repository agent skill](.agents/skills/worldblox-generator/SKILL.md)

[Generation trial ledger](research/TRIALS.md) · [Regional generation strategy](research/region-to-roblox.md)

The [report checks](research/report-checks/README.md), [Jev evaluation](research/transfer/san-francisco/jev-evaluation/README.md) and [historical experiment scripts](research/experiment-archive/README.md) are in `research/`. The [generator package](worldblox/) and [its tests](tests/) are separate from the [editable report](report/site/index.html).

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

The command above uses the worldwide source stack in every bounding box, including Berkeley. For historical comparisons only, add `--regional-evidence` to enable local survey data and registered landmark facades.

Generate the current Berkeley exterior and local Roblox Studio places with OpenStreetMap, lidar, mapped paving and procedural materials. This build uses shared facade rules for every building and reads no photographic inputs.

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/berkeley-map-lidar
```

### Build with a city facade profile

The same procedural pipeline can build a city selection from a facade profile and the worldwide source stack. The profile supplies geographic bounds, district views, facade family mixes, bay spacing, and finishes. The compiler applies those rules to mapped building parts and streets, then fits the roofs, recesses, and paving with the shared geometry code. Individual buildings use map data and inferred details. This workflow uses no building-specific photographs.

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/fremont-downtown \
  --city-profile worldblox/data/cities/fremont-downtown.json
```

Use a fresh output directory for a new build. Pass `--bounds WEST SOUTH EAST NORTH` to compile another selection with the same profile. Studio builds package generated meshes, texture maps, and collision data directly into a walkable `.rbxlx` in `Roblox Studio/`. The compiler records its tile checks and generation receipt alongside the place. Use its launcher to load the native MeshParts in Studio or open the place and press Play. For the separate GLB research workflow, pass `--export-glb`. Existing `--skip-studio` and `--reuse-geometry` commands also use the GLB workflow.

Add `--streetscape` to generate sidewalks where mapped road tags identify their sides, blend coarse background land cover, and vary facade spacing by family and wall role. This mode also adds storefront relief, concrete joints, and inferred gables for eligible homes without roof measurements. Mapped roof shapes and existing paved geometry take precedence. The Berkeley run accepts the same mode with `--art-directed --facade-detail --campus-refinement`. The [streetscape benchmark](research/berkeley/accuracy-pilot/benchmark_streetscape.py) reopens both exports and checks the candidate against a frozen baseline.

To retain Berkeley's Roofer evidence in a direct Studio build, pass the NPZ guide directory to `--roof-guides`. Generate it from the pinned Roofer CityJSON records, or supply the Roofer binary to the campus builder with `--roofer`.

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/map_lidar_roofs.py \
  build/berkeley-art-directed/dense-roof-guides build/berkeley-roof-arrays
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/berkeley-native \
  --art-directed --facade-detail --campus-refinement --campus-studio --streetscape \
  --roof-guides build/berkeley-roof-arrays
```

The [native parity benchmark](research/berkeley/accuracy-pilot/benchmark_native.py) compares indexed mesh payloads, texture pixels, collision settings, module transforms, cameras, and accuracy receipts from the two Studio packages. [Berkeley and Fremont parity and live Studio readbacks](research/transfer/studio-benchmark/native-parity/README.md)

Add `--fit-roofs` to adjust roof heights where the survey has direct surface measurements and a usable vegetation screen. Supply `--roof-guides DIRECTORY` to use source-matched native roof planes wherever eight neighboring measurements support them. Both options retain the original floor and footprint, and the manifest records evidence and abstentions for each ordinary shell. [Campus results and exact commands](research/berkeley/roofer/campus-results.md)

With source-matched `--roof-guides DIRECTORY`, the optional `--select-planar-roofs` compares complete native solids against the existing shell using the surface raster. For the Berkeley pilot, `python research/transfer/bridge-decks/roof_cells.py BASE_COMPILED_REGION NATIVE_GUIDES FRESH_OBSERVATIONS_DIR` prepares metre-cell median elevations from the native solver's classified construction returns. Supply `--roof-guides NATIVE_GUIDES --roof-observations FRESH_OBSERVATIONS_DIR` to select using those cells. The compiler checks the source snapshot and cell archive digest, evaluates eaves and interiors separately, and preserves the original foundation when selecting a simpler, closed shell. Mapped entrance recesses, raised walking decks, and hosts with attached geometry are excluded from replacement. [Paired measurements on every selected building](research/transfer/bridge-decks/checked-planar-grade.json)

Add `--fit-walking-decks` to fit an exposed elevated walking surface where a mapped upper-level path crosses a building and native surface measurements support the same elevation across its footprint. Inside a fitted footprint, the compiler places the path material on the deck. A bridge tag, conflicting levels, or a second coherent upper surface prevents the whole-part fit. The default global elevation and land-cover adapter has no direct roof observations. The Berkeley survey build can use `--regional-evidence --fit-walking-decks`.

The optional `--trial-path-entrances` pass places a recessed opening where a mapped entrance coincides with an outdoor path endpoint and a supported exterior wall. The entrance position comes from the map. The 16 cm depth is an estimate. It is available on both flat-colored and aerial-textured shells. [Berkeley readback](research/transfer/entrance-relief/surveyed-pocket-grade.json)

Add `--wall-observations DIRECTORY` to reconstruct projecting wall details from registered LiDAR. The directory contains `edges.json` and `primary_lidar.npz`. Prepare it for the selected bounding box with `python research/berkeley/wall-observability/extract.py --package EXISTING_PACKAGE --cache SURVEY_CACHE --output DIRECTORY --construction-only` using the supported survey cache format. A separate earlier flight is optional for grading. The compiler checks source identity, looks for repeated depth changes along exposed walls, and writes solid geometry where the existing shell supports it. [Cross-flight Berkeley measurements](research/transfer/facade-depth/campus-surveyed-wall-members-fixed.json)

For a different bounding box, `--survey-rasters GROUND_DIR SURFACE_DIR` accepts a matched pair of local elevation snapshots. Each directory contains a floating-point 2D `ground.npy` (the longstanding snapshot filename in both directories) and `source.json` with `bounds` (west, south, east, north), `spacing_m`, `margin_m`, `vertical_datum`, and the NPY file's `sha256`. Both rasters must use elevations in metres, the same datum and dimensions, and the selected bounding box’s local east/south frame. Row and column zero are at minus the margin in both axes. Ground elevations must be finite throughout. Surface gaps may be NaN. Include provider, credit, and capture metadata in each source record for export. [Barbican transfer measurements](research/transfer/walkway-obstructions/barbican-compiled-walking-decks.json)

Add `--fit-ground-preserve-routes` to fit measured bare-earth elevations while preserving existing terrain beneath stairs, bridges and fixed-surface crossings. The Berkeley experiment tested the exported terrain and walking clearances across the campus. [Method, measurements and replay](research/berkeley/constrained-ground-fit/README.md)

Add `--low-relief-paving` to place ordinary pavement 2.8 cm above the terrain facets. On the survey-backed Berkeley grid, this reduced error against an earlier flight on both walkways and other roads. Measured curb and ramp profiles still need separate geometry. [Paving trial](research/transfer/north-wall/low-paving-ground-reference.json)

Add `--ground-detail` to synthesize fine ground texture from mapped grass and supported near-infrared imagery in a survey-backed build. [Ground comparison at Memorial Glade](research/progress-images/figures/p516-memorial-glade.jpg)

The first build downloads public source snapshots into `.cache/`. Subsequent builds reuse them. An existing output directory is protected. Use a new path to compare builds. The build with the same cached inputs and frozen rule can be reproduced without any agent requests. Omit `--policy` to use the handwritten roof estimator. Exact future reproduction also requires the recorded source versions. The [snapshot identifiers](research/berkeley/split.json) include hashes of the OSM responses and the 2021 LiDAR snapshot manifest.

To generate another region, pass `--bounds WEST SOUTH EAST NORTH` and a fresh output path. For example:

```sh
python -m worldblox.build --bounds 36.8200 -1.2870 36.8215 -1.2855 --policy worldblox/data/policies/roof-v1.json --output build/nairobi
```

Pass `--roblox-native` to the same command to package the base regional geometry directly into a local Studio place. The city profile workflow layers the architectural kits and streetscape refinements over that base compiler.

The regional frame uses X east, Y up and Z south, in meters. Tiles are 143.36 m on each full side. A building crossing an internal tile boundary belongs to a single tile. External boundary cuts clip buildings and scenery. Roads, stairs, bridges and trees use mapped features, with additional canopy peaks in mapped woods where LiDAR exists. The campus has four-band aerial photography, a measured ground surface and an independently flown reference scan. Elsewhere, the current fallback uses public surface elevations, land cover, mapped buildings and height priors. Measured campus fidelity depends on that regional evidence. [OSM attribution and ODbL](https://www.openstreetmap.org/copyright) · [USGS primary survey](https://www.fisheries.noaa.gov/inport/item/71712) · [Earlier survey](https://www.fisheries.noaa.gov/inport/item/58957) · [California NAIP](https://publish.data.ca.gov/dataset/naip-2022-4-band-60cm-california) · [Copernicus](https://registry.opendata.aws/copernicus-dem/) · [WorldCover](https://esa-worldcover.org/en/data-access) · [ETOPO](https://www.ncei.noaa.gov/products/etopo-global-relief-model)

## Open in Roblox Studio

For the current native Berkeley streetscape, open the `.rbxlx` created by the [native campus recipe](research/transfer/studio-benchmark/native-parity/README.md#replay) and press **Play**.

The P516 review file is `build/berkeley-p516-campus-review/campus-with-south-hall.glb`. It includes detailed South Hall, the updated Campanile and Wheeler Hall's south facade. All 66 tiles passed export verification. P509 is the last combined review checked through Studio's standard importer. The review GLBs are local build artifacts. [Handoff, comparisons and replay](HANDOFF.md#latest-campus-and-baseline)

To inspect the separate walking-distance facade experiment, use `build/giannini-views/giannini-entrance-studio.glb`. Studio verified its 35,014 triangles and real-scale dimensions in a local edit-mode window. The building study has gaps in the measured masonry. [Entrance measurements and native preview](research/berkeley/giannini-views/README.md)

For the Giannini entrance comparison, open the local **Giannini Hall - Portal and stereo** place with the macOS launcher. The left model uses 70 architectural marks in three photographs; the right model shows the wider automatically measured surface. A separate 77-triangle study used 32 marks in one photograph together with multi-view depth. [Open the comparison](research/berkeley/giannini-portal/open-comparison.command) · [How to rebuild it](research/berkeley/giannini-portal/README.md) · [Reduced supervision results](research/berkeley/giannini-portal-budget/fresh-camera.md)

The [South Hall reconstruction experiment](research/berkeley/south-hall/README.md) generates one detailed building from LiDAR, exterior photographs and architectural references. Its local model is `build/south-hall-final/south-hall.glb`. The native Studio inspection has 58 anchored MeshParts and includes all four elevations, recessed windows, the mansard roof and the accessible entrance beneath the porch.

1. Open a blank Baseplate. Choose **File → Import** and select the combined Berkeley review file or `campus.glb` from your own build output.
2. Set **Scale Unit** to **Meter**. Enable **Anchored** and **Add to Workspace**. Disable **Merge Meshes** and **Upload to Roblox** for a local inspection. Use the model’s imported scene position to keep its original orientation.
3. Select the model and press **F** to frame it. The expected horizontal size is **5,593.3 × 2,893.8 studs**. Paste [the size check](scripts/studio_check.luau) in Studio’s Command Bar with the model selected. The separate `scale-28m.glb` has a known 100-stud long axis at the same scale.
4. For smaller imports, choose files in `tiles/` with **Set Pivot to Scene Origin** enabled. Keep each Model named after its file stem, select the imported Models and run the generated `place_tiles.luau` in the Command Bar. It restores the absolute tile positions relative to the campus center. [Studio importer](https://create.roblox.com/docs/studio/importer) · [Roblox units](https://create.roblox.com/docs/physics/units)

The output includes per-tile SHA-256 hashes, origin offsets and source feature IDs in `manifest.json`, source lineage in `sources.json`, mesh and roof counts in `quality.json`, and shared-edge samples in `terrain/`. To regenerate the render views and validate glTF:

```sh
blender -b -P scripts/render.py -- build/berkeley
npm install --prefix /tmp/worldblox-tools gltf-validator@2.0.0-dev.3.10
node scripts/validate_gltf.cjs build/berkeley /tmp/worldblox-tools/node_modules/gltf-validator
```

An optional terrain fitter adjusts the existing vertices to direct bare-earth measurements. Add `--fit-ground` on a survey-backed Berkeley build. The [two-country comparison](research/terrain-fit/README.md) records measured gains and the remaining stair and bridge conflicts. The optional `ifc` extra installs IfcOpenShell for the [regional exterior-source experiment](research/transfer/ifc-exterior/README.md).

## Preview a textured Worldblox GLB in Studio

`studio_preview` rebuilds static GLB geometry as textured MeshParts for local inspection. On macOS the generated launcher opens the result in Edit mode using Roblox Studio MCP. You can also open the place directly and press **Play**. Keep the launcher, its Python helper, the conversion report and the place together.

```sh
python -m worldblox.studio_preview build/berkeley/campus.glb --output build/studio-berkeley
python -m worldblox.studio_preview build/berkeley/manifest.json \
  --tile r00_c00 --tile r00_c01 --output build/studio-berkeley-tiles
```

The converter uses 0.28 meters per stud for standalone GLBs unless you supply `--meters-per-stud`. The manifest supplies scale and tile positions for regional builds. Use adjacent tiles to inspect larger areas a few tiles at a time. Embedded base-color and normal maps retain their dimensions, and packed roughness and metallic channels become separate Roblox maps. Rendered lighting and normal-map tangent frames depend on the engine. The local preview supports static triangles, opaque materials, and embedded textures up to 1024 pixels per dimension. The geometry and textures are recreated from the stored inputs each session.

## Convert an existing GLB into editable Roblox parts

Run the converter from the activated project environment. Open the resulting place in Studio, or choose an output filename ending in `.rbxmx` to insert the model into an existing place.

```sh
python -m worldblox.glb_to_roblox build/berkeley/campus.glb build/berkeley/campus.rbxlx
```

The converter bakes static scene transforms, groups parts by source mesh node and uses 0.28 meters per stud. Single-color cuboid meshes become solid blocks, matching rectangular triangle pairs become thin panels, and the remaining surfaces become wedges. Use `--meters-per-stud` to change scale or `--thickness` to change the panel thickness in studs (default 0.05). Subminimum geometry is counted in the command output.

Each triangle gets one color from its material, vertex colors, and the base texture sampled at its UV centroid with repeat wrapping. Texture detail within a triangle, PBR maps, animation and rigs are omitted. Ground geometry converts into parts as well. For dense meshes, convert a tile first to check the instance count and appearance.

## Run the agents

The [regional generation and evaluation guide](research/region-to-roblox.md) describes local calibration, automatic street-frame selection and grading the emitted mesh for every building and tile. Its commands cover the whole Berkeley selection and transfer runs outside California.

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

The walking-scale build adds a real opening beneath South Hall’s entrance arch, projecting piers, landings, stair geometry, and 12 framed windows. Two CC0 photographs from one 2013 session constrain the central east facade. Roofs elsewhere still use the Worldblox LiDAR interpolator. Native Roofer generated a separate South Hall candidate with 434 triangles and lower median roof-height error, alongside a larger 90th-percentile error. [Facade reconstruction](worldblox/data/facades/README.md) · [Roofer comparison](research/berkeley/ground-roof-evaluation/README.md)

Across the grid, mapped positions support 79 walls and 34 modeled doors on 24 building features. Most wall detail remains unobserved. To inspect a new build at ground level, run `python -m worldblox.street_review build/berkeley` against its exported meshes. The local comparison assembly is `build/berkeley-walking-scale/campus.glb`. The earlier 926-mesh assembly was inspected in Studio. The walking-scale assembly has been checked in Blender and with the glTF validator. [Source coverage and measured improvements](research/berkeley/source-assessment.md) · [Milestones](PLAN.md)
