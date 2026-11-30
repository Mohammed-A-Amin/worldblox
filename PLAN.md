# Worldblox implementation plan

## Goal

Build an offline generator that takes a geographic selection and produces real-scale exterior meshes for Roblox Studio. Milestone 1 is one reproducible build of the entire selected Berkeley grid. The research question is whether agents can improve a shared generator’s accuracy on unfamiliar places at a fixed rendering budget.

## Requirements and acceptance checks

| Berkeley build setting | Agreed value |
| --- | --- |
| WGS84 bounds, west / south / east / north | `[-122.2670, 37.8681, -122.2492, 37.8754]` |
| Ground extent | Approximately 1,566 m east–west by 810 m north–south, or 1.27 km² |
| Grid | 11 columns × 6 rows, anchored at the northwest of the projected extent |
| Tile size | 143.36 m × 143.36 m, or 512 × 512 Roblox studs |
| Output boundary | Include everything within the screenshot-derived bounds. Clip the east and south edge tiles to the selection. |
| Deliverables | Tile-local GLBs, terrain heights and materials, placement and source manifests, fixed-camera renders, and a campus-wide quality report |

Account for all 66 tile positions. A surveyed 28 m span must import at 100 studs with the correct orientation. Neighboring terrain and paths must meet, cross-tile buildings must appear once, and equivalent pinned inputs must reproduce the same geometry. Report missing source coverage alongside accuracy. [Berkeley selection](https://www.openstreetmap.org/export?bbox=-122.2670%2C37.8681%2C-122.2492%2C37.8754) · [Roblox units](https://create.roblox.com/docs/physics/units)

## Constraints and assumptions

- The agreed coordinates are the build contract. Their original match to the screenshot was approximate. The scope covers terrain, water, vegetation, roads, paths, plazas, steps, supported outdoor objects, and building exteriors.
- Source adapters may differ by region. They must return the same kinds of observations with source ID, capture date, license, coordinate system, resolution, and upstream lineage. Track observed, inferred, and unavailable features separately.
- Agent spending is capped at $50 total. The released program generates regions offline without per-tile model calls.

## Approach and data flow

1. **Collect and align.** Index source coverage globally with S2. Compile the selection in a local metric frame, record the grid origin, and reconcile vertical datums. Fetch a margin and complete features before clipping. Deduplicate footprints, preserve parts and courtyards, and assign stable feature IDs. [S2 indexing](https://s2geometry.io/devguide/s2cell_hierarchy.html) · [PROJ](https://proj.org/en/stable/operations/projections/aeqd.html)
2. **Generate terrain and exteriors.** Build one shared ground grid, connect roads and paths, preserve bridge decks and water levels, and combine tree observations with canopy evidence. For each building, align its footprint, separate roof returns from vegetation, fit competing roof planes and ridges, and close the shell to ground. When measurements are sparse, use documented heights or simpler estimated geometry. [PDAL spatial queries](https://pdal.io/en/latest/stages/readers.ept.html) · [Roofer input requirements](https://innovation.3dbag.nl/roofer/data_requirements.html) · [Roof fitting](https://innovation.3dbag.nl/roofer/reconstruct_params.html)
3. **Recover visible detail.** Register licensed exterior images against each shell. Rectify visible walls, propose windows and doors with Grounding DINO, refine masks with SAM 2, and project accepted features into wall coordinates. Recover depth only where supported. Compare the benefit of geometry for arches, stairs, and porticos against materials for shallow trim, brick, or roofing. [OpenCV camera pose](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) · [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) · [SAM 2](https://github.com/facebookresearch/sam2) · [Procedural facade reconstruction](https://www.cs.purdue.edu/cgvlab/papers/aliaga/eg18.pdf)
4. **Export and inspect.** Use Python 3.12 for the compiler, policy, and grader. Use GDAL/PROJ, PDAL, Shapely, NumPy/SciPy, OpenCV, PyTorch, Roofer’s CLI, and Trimesh for their respective stages. Export indexed triangles with normals, UVs, and material groups. Use Luau for Studio assembly and Blender for offline reference-camera renders. Validate the 20,000-triangle per-mesh ceiling, scale, seams, and material import in Studio. [Trimesh](https://trimesh.org/) · [Mesh specifications](https://create.roblox.com/docs/art/modeling/specifications) · [Studio importer](https://create.roblox.com/docs/studio/importer) · [glTF validator](https://github.com/KhronosGroup/glTF-Validator)

### Data sources

| Observation | Berkeley | Global or regional alternatives |
| --- | --- | --- |
| Footprints, parts, paths, roads, and water | [Northern California OSM](https://download.geofabrik.de/north-america/us/california/norcal.html) | [Worldwide OSM extracts](https://download.geofabrik.de/) and [Overture Buildings](https://docs.overturemaps.org/guides/buildings/). Overture can reuse OSM, so retain lineage when grading. |
| Ground and roof elevations | [Alameda County 2021 LiDAR](https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json) | Use local LiDAR or surveyed surfaces where available. [Copernicus GLO-30](https://registry.opendata.aws/copernicus-dem/) and [NOAA ETOPO](https://www.ncei.noaa.gov/products/etopo-global-relief-model) provide coarser fallback surfaces. |
| Ground appearance and vegetation | [California 2022 four-band NAIP](https://publish.data.ca.gov/dataset/naip-2022-4-band-60cm-california) | Licensed regional aerial imagery, [ESA WorldCover](https://esa-worldcover.org/en/data-access), and [coastlines](https://osmdata.openstreetmap.de/data/land-polygons.html). |
| Facades and surface materials | [South Hall CC0 view 1](https://commons.wikimedia.org/wiki/File:South_Hall_-_University_of_California,_Berkeley_-_DSC04885.JPG) and [view 2](https://commons.wikimedia.org/wiki/File:South_Hall_-_University_of_California,_Berkeley_-_DSC04888.JPG) are one capture session. | Registered, individually licensed images or surveyed elevations, plus [CC0 tileable materials](https://polyhaven.com/license). Grade only visible, comparable features in independent views. |

### How the agents improve generation

Use OpenEvolve with six coding roles, two visual-review roles, and one fixed numerical evaluator. Two coding roles work on roof and ground geometry, two on facade recovery, and two on outdoor detail and geometry allocation. The first reviewer identifies discrepancies in anonymous candidate renders. The second checks visibility, date, and evidence for each discrepancy. The evaluator measures the exported assets and returns localized residuals, geometry and feature scores, coverage, and cost. [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) · [Evaluator with artifacts](https://github.com/algorithmicsuperintelligence/openevolve/blob/c888f9b4c8505d3694a1ca8907b5fcbeb1e1bdb7/examples/circle_packing_with_artifacts/evaluator.py)

Start with three rounds of six proposals per run. Each candidate edits the shared Python policy. Inputs include measurement density, roof residuals, camera error, independent view count, visibility, and remaining geometry budget. Keep place names, landmark IDs, and city-specific branches out of this policy. Give candidates identical development data and budgets. Freeze the selected program before geographic testing. [Qwen3-Coder](https://openrouter.ai/qwen/qwen3-coder/api) · [Qwen3-VL](https://openrouter.ai/qwen/qwen3-vl-32b-instruct/api)

## Implementation checklist

- [x] **Milestone 1a — Freeze the Berkeley grid and evidence.** Inventory all 66 positions. Reserve contiguous blocks, independent photo sessions, and stable roofs from the [earlier USGS survey](https://www.fisheries.noaa.gov/inport/item/58957) for evaluation. Check acquisition dates and align stable ground across surveys.
- [x] **Milestone 1b — Build the handwritten baseline over the complete rectangle.** Export and reload a metric fixture. Render the entire grid, retain a coverage map and report per-feature errors. In-Studio scale confirmation is tracked under 1d.
- [ ] **Milestone 1c — Evaluate agent changes.** Compare [Arnis Roblox](https://github.com/adpena/arnis-roblox), the handwritten generator, equal-trial random search, and the agent-improved generator. Give the three project variants identical evidence and budgets. Compare roofs with [City3D](https://github.com/tudelft3d/City3D) on buildings with suitable inputs.
- [ ] **Milestone 1d — Deliver and inspect the complete Berkeley grid.** Import the best validated variant into Studio and run the campus-wide acceptance checks. Deliver renders and the report, including unresolved errors and source attribution.
- [ ] **Milestone 2 — Measure geographic transfer.** Freeze the rules for Rotterdam and Tokyo, running each once with global defaults and once with [3DBAG](https://docs.3dbag.nl/en/delivery/webservices/) or [PLATEAU](https://www.geospatial.jp/ckan/dataset/plateau-13101-chiyoda-ku-2025). Test a Nairobi block, French cropland, Greenland ice, and open Pacific water. Track supplied versus reconstructed geometry. Use [Building3D](https://building3d.ucalgary.ca/benchmark.php) for external roof comparisons under its published protocol.

## Decisions and tradeoffs

The WorldCraft idea adopted here is agent feedback on a reusable program. Existing work already covers playable maps, airborne campus reconstruction, and procedural facades. The claim to test is improved accuracy on unseen places at equal rendering cost. If the handwritten generator wins on validation, it remains the release version. [WorldCraft](https://www.worldcraft.gg/) · [Arnis wall generator](https://github.com/adpena/arnis-roblox/blob/ff7984f990336da1d9f303d54b3f2e223bfdab35/rust/crates/arbx_roblox_export/src/wall_surface.rs) · [Berkeley airborne reconstruction](https://www-video.eecs.berkeley.edu/~avz/aironly.htm)

## Verification and limitations

An earlier exploratory fit on withheld patches from one flight reduced median roof-height error from 0.71 m to 0.20 m at South Hall and from 0.66 m to 0.09 m at Wheeler. South Hall’s 90th-percentile fitted error was 1.68 m. Those experiments predate this repository. The implementation now produces and validates the entire Berkeley rectangle. It uses aligned local metric coordinates and direct point-bin/triangulation routines. The higher-resolution source pipeline and map adapters have shipped for this area. Global S2 indexing, worldwide high-resolution facade coverage, and formal cross-city accuracy comparisons remain planned.

**Observed pilot results.** The assembled scene contains 926 meshes, 1,175,162 triangles and 400 unique mapped building or building-part IDs. Of 402 clipped exterior pieces, 395 use airborne return heights and seven use priors. The 2021 surface covers 99.57% of the 1 m evaluation cells. Reviewers inspected the baseline overview and landmark renders against the source evidence. Registered observations recover 12 distinct windows and a 171.95 m² wall patch on South Hall. The two source images share one 2013 capture session and controls were selected with assistance. Independent opening precision and recall across campus remain unmeasured.

| Check run | Observed outcome |
| --- | --- |
| Three rounds × six Codex proposals through OpenEvolve | One rule frozen on 17 western roofs. On 11 eastern buildings the agent median was 0.271 m, p90 1.806 m. The seed gave 0.280 m and 1.848 m. Random search led on the building-weighted score. |
| Independent Arnis control | 807 common airborne reference positions. Median height discrepancy was 0.27 m for Worldblox and 3.71 m for Arnis with different source inputs. |
| Two full command-line builds with the frozen program | 138 outputs were byte-identical, including the assembly, 66 tile GLBs and 66 height grids. |
| GLB reload and Khronos validation | 115 exact terrain seams, zero topology defects, largest mesh 14,236 triangles and 68 validated files with zero errors or warnings, including the separate 28 m fixture. |
| Paved-surface continuity | 109 internal edges intersect mapped paved surfaces. Their total cut-face area was 502.709 m², with 0.105 m² unmatched at 1 mm comparison precision. |
| Geographic transfer smoke tests | Four-tile Nairobi and Pacific regions generated and verified. Elevation/land-cover adapters also acquired small French cropland, Greenland ice and date-line-crossing ocean samples. Roof accuracy outside Berkeley remains unmeasured. |
| City3D external control | Compiled the upstream solver. The 11-building and single-building solver trials reached their wall-time limits without exporting a mesh. A numerical City3D comparison remains open. [Run details](research/berkeley/city3d-run.md) |
| Roblox Studio | The installed desktop app reached Quick Sign In. Local import and in-engine scale and appearance inspection await the user's session. |

For commands, source credits, independent baseline details and raw grades, see [the generator guide](README.md) and [the Berkeley run records](research/berkeley/).

### Accounts and API keys

The selected public Berkeley inputs require no paid key. A Roblox creator account supports manual Studio import. Use one [OpenRouter key](https://openrouter.ai/docs/api/api-reference/api-keys/create-keys) with a $50 lifetime limit for the offline agent experiment. Approved [Hugging Face benchmark access](https://huggingface.co/datasets/Building3D/Building3D) is needed for programmatic access to the gated academic dataset. A [Roblox Open Cloud key](https://create.roblox.com/docs/cloud/guides/usage-assets) is optional for later upload automation.
