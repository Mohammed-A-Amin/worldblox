# Worldblox implementation plan

## Architecture walkthrough design

- **Goal.** Show where Jev gets its building data and how its choice reaches the mesh builder while people watch the walkthrough.
- **Requirements and checks.** Trace the labeled map-to-Jev and Jev-to-mesh connections, plus the independent street geometry connection, on phones and desktops. Keep all six chapters in playback and keyboard order, with working deep links and reduced-motion support.
- **Constraints and assumptions.** Use the existing map imagery and gameplay. Put the measured San Francisco results in the context of the three city builds. Use the English spelling “facade” in display copy.
- **Approach and data flow.** Draw the two paths from the selected map area. Terrain and streets supply geometry. The map supplies building footprints and tags to Jev, whose building-use choice guides the facade rule. Both paths lead to mesh assembly, then Roblox Studio.
- **Implementation checklist.** Confirm the links against the presentation and compiler. Draw and label both branches. Test arrow direction, stage selection and layout, then publish and verify the live figure.
- **Decisions and tradeoffs.** Pair the film with a reading panel on wide screens. Put navigation ahead of changing details on phones. Preserve the original experimental records.
- **Verification and limitations.** Chromium checks traced all six connections at ten viewport widths from 320 to 1,440 pixels. Playback and keyboard selection followed the film order, and all three Jev scenes highlighted its map input and mesh guidance. The static diagram and reduced-motion view also passed. The Dogpatch display reads the recorded San Francisco holdout response.

## Report publishing and teammate handoff

- **Goal.** Keep the report, generator and Jev integration on the team’s private `main` and publish the report on Vercel.
- **Requirements and acceptance checks.** Preserve the original public link and every report asset. Trace a push through GitHub Actions to a ready Vercel production deployment. Verify the live article, evidence download, media and legacy routes.
- **Constraints and assumptions.** All three teammates have GitHub write access. The personal Vercel Hobby account hosts the course projects. A public release repository contains only the site files that visitors can access.
- **Approach and data flow.** Team members edit `report/site/` on GitHub. Actions copies that folder to the publishing repository. Vercel follows its main branch. The previous Sites address forwards to Vercel.
- **Implementation checklist.** Audit the contributor branches and stash. Integrate Jev and the report. Preserve experimental source and confirm its provenance. Test the generator and the report checks. Push to main and verify production.
- **Decisions and tradeoffs.** Commit the editable sources, public data and submission PDF. Exclude private service credentials, vendor installations and generated places. Keep archival scripts in their original layout and document machine-local inputs.
- **Verification and limitations.** The integrated suite passed with 228 tests and one skip. The archive has 619 distinct sources across 624 original locations. [GitHub Actions run 49165987413](https://github.com/Mohammed-A-Amin/worldblox/actions/runs/49165987413) published the report from main. Vercel served all 60 files with matching hashes, accepted a partial video request and passed the playback checks at 320, 390, 768 and 1,440 pixels. The original Sites address retained the timeline and South Hall deep links.

## Goal

Build an offline generator that takes a geographic selection and produces real-scale exterior meshes for Roblox Studio. Milestone 1 is one reproducible build of the entire selected Berkeley grid. The optimization goal is to minimize how often agents must refine individual buildings, walkways or other features while meeting measured accuracy, coverage and rendering budgets on unfamiliar regions. Count repeat visits to the same feature. Berkeley is the development pilot.

## Requirements and acceptance checks

Every selected region is evaluated against its real location at the dates of the available observations. Track scale, position, shape and appearance separately. Compare the delivered meshes to independent observations where available and report the denominator, errors and missing coverage. Keep detail based only on architectural plausibility in explicitly labeled experiments.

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

The production bounding-box generator must use globally queryable sources. Berkeley-specific measurements and models serve as external evaluation evidence or separately labeled historical experiments. Compare new sources on multiple regions and check upstream overlap before treating their measurements as independent.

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

The 400 building packets and 66 environment packets in the Berkeley pilot are units for automatic evaluation. A packet does not trigger a model call. Start each new region with frozen shared rules. Fit numerical parameters to local construction data where available, keeping a regional override only if it improves validation on other blocks. Prefer scale-normalized inputs such as survey density, roof slope, supported viewing angles and path grade over place identities.

Group recurrent development failures by the mechanism that could fix them. Give an agent a representative example, a difficult variant and a known-good control. Re-run the proposed shared correction across the group, neighboring features and other regions that use the same rule. Escalate a particular location when real evidence can distinguish competing geometries and shared rules still fail. When observations are missing, record the missing evidence and retain a coarse or explicitly inferred result. Reopen the case when a new observation or generator version arrives.

For the next experiment, freeze per-feature-type error and coverage targets before opening a new geographic test area. Compare a shared generator alone, individual feature refinement and grouped refinement at equal agent and mesh budgets. Report agent-refined features per 100, total revision rounds including repeated visits, data-acquisition and review cost, the fraction with independent evidence, and errors among features allowed through automatically. Randomly audit apparently successful cases within each region and feature type. Keep a fresh city and capture session for final evaluation. A smaller work queue counts as a gain only when those quality and coverage targets still hold. This design draws on [selective prediction](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) and [diverse batch selection](https://papers.nips.cc/paper_files/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html).

When targeted program search is warranted, assign proposal workers to the observed failure family. Use anonymous candidate renders for visual review and check visibility, date and source independence for each discrepancy. The numerical evaluator measures the exported assets and returns errors, coverage and cost. Ordinary production regions can reuse a frozen rule without any new model calls. [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) · [Evaluator with artifacts](https://github.com/algorithmicsuperintelligence/openevolve/blob/c888f9b4c8505d3694a1ca8907b5fcbeb1e1bdb7/examples/circle_packing_with_artifacts/evaluator.py)

The Berkeley roof pilot used three rounds of six proposals to test a shared Python policy. Stop a search when its target is met, further rounds do not improve development performance within budget, or new observations are required. Give competing approaches identical development evidence and budgets, freeze programs before geographic testing and report work spent on rejected proposals. [Roof experiment results](research/berkeley/results.json)

In a retrospective test, a queue ranked using roof elevation range from the compiled model selected 45 of 179 eastern Berkeley features and contained 11 of 13 known large roof discrepancies. Sixty-three features lacked adequate independent labels. Keep this signal for prioritization while collecting an independent audit of unselected buildings. A separate shared path correction cleared 408 of 520 buried samples across the grid with zero new sampled failures. The first result measures queue selection and the second measures a geometry change. Neither measured production agent calls saved. [Roof queue experiment](research/berkeley/refinement-routing/results.json) · [Path comparison](research/berkeley/ground-roof-evaluation/route-comparison.json)

## Implementation checklist

### Optional Jev building-use selection

- [x] Trace the San Francisco city profile through family selection and the saved building receipt.
- [x] Send the frozen placement question and blinded map evidence only. Bound requests and replay responses by request hash.
- [x] Check the full family planner, offline cache replay, invalid and unavailable responses, explicit mapped evidence and unavailable family pools.
- [x] Verify CLI help, import the recorded 48 responses and rebuild Washington Square. Every one of the 22 changed families also changed its native facade module inventory. The 24,425 baseline placement records matched the team’s archived district. The full project suite passed with `PYTHONPATH=.:research/transfer/return-roofs python -m pytest -q` (228 passed, one skipped, two existing raster warnings).


### Shared-rule research round

1. [x] Freeze local-fit controls and independent geographic checks, then compare fixed-budget terrain corrections in Berkeley and Rotterdam. [Protocol](research/terrain-fit/protocol.md)
2. [x] Diagnose repeated roof and walkway discrepancies against primary and independent evidence. Test whether one mechanism can remove multiple cases and count regressions.
3. [x] Imported design geometry with zero per-opening edits across two IFC authoring systems. Corroborating the wall host and exterior space boundary recovered 47 design windows on the second project. Independently measured scan support was partial on the first project. [Inputs, commands and measured coverage](research/transfer/ifc-exterior/README.md)
4. [ ] Verify the selected artifacts, reproduce the tests and record evidence gaps before promoting a rule to the full campus.

The development packet builder grouped 65 western Berkeley findings into seven investigations with 15 distinct example subjects. Nairobi and ocean tests produced two and zero investigations respectively. Promotion requires an accuracy and coverage comparison on untouched cases, plus counts of unique individually edited features, repeat visits, shared development rounds and total cost. Keep evidence requests separate from geometry edits. [Packet builder and replay](research/review-groups/README.md) · [Fixed-size random audit design](research/berkeley/refinement-routing/README.md)

### Walking-distance generation round

1. [x] Fix the existing full campus and Oakland comparison region, include the existing crown setback as control and freeze the path-overhang alternatives. [Canopy protocol](research/berkeley/path-canopy/protocol.md)
2. [x] Reopened candidate geometry in three regions, graded path clearance, earlier-flight foliage coverage and checked city stem support. The stair and window studies measured the physical output. [Canopy](research/berkeley/path-canopy/README.md) · [Stairs](research/berkeley/route-profile-trials/README.md) · [Window reconstruction](research/transfer/etrims-windows/README.md)
3. [x] Shipped the measured foliage rule as an opt-in compiler option. The 66-tile Berkeley build passed all 68 GLB checks, Mosswood transferred and the source-poor Nairobi control was byte-identical. Stair raises and the crop scheduler did not qualify for integration. [Compiler replay](research/berkeley/path-canopy/compiled.json)

The combined, replayed campus now resides in `build/berkeley-walking-survey-v4/campus.glb`. It adds the measured roof-perimeter vertex correction to the previous canopy and roof fit across 66 tiles. The assembly and individual tiles agree on all 1,030 mesh/material payloads. The native window/surface experiment has its own photo and laser grades. The external third scan confirmed 39,165/56,029 depth sites within 5 cm with zero premature intersections on 14,371 measured rays. Applicability in Berkeley depends on actual vertical observations and camera registration per wall. [Campus composition](research/berkeley/eave-edges/combined-berkeley.json) · [Facade trials and portable conditions](research/transfer/facade-view-coverage/README.md) · [Berkeley wall inventory](research/berkeley/wall-observability/coverage.json)

### Building generator and evaluator trials

The [per-trial ledger](research/TRIALS.md) records frozen alternatives, individual outcomes, source links and decisions. The [native roof protocol](research/berkeley/roofer/campus-protocol.md) covers input density, construction-only selection, physical assembly, foundation contact and model disagreement.

**Compiler acceptance for fitted roofs.** Expose the fixed-topology fit as an opt-in normal build path with optional source-pinned native guides. Preserve all original sources, floors, footprints and textures. With missing roof observations the option must retain the original mesh. Run focused geometry and source-mismatch tests, rebuild Berkeley through the CLI, grade reloaded geometry, replay the low-evidence geographic fallback and run the full test suite. Whole-solid replacement remains a separately graded experiment.

1. [x] Compare preserving a surveyed mesh, a flat extrusion and the Berkeley robust fitter on two Dutch blocks. Freeze a construction-only triage rule before three new windows. It caught two of four measured roof discrepancies above 2 m. Automatic acceptance still requires outside evidence. [Protocols and results](research/transfer/rotterdam/README.md)
2. [x] Run native plane-and-ridge reconstruction on the full campus building inventory, compare it with existing exterior shells on paired independent sites, and retain deterministic fallbacks for missing or invalid solids. Compare with native raw-cloud runs on disjoint buildings to measure the cost of point decimation.
3. [ ] Compare automatic physical facade recovery from calibrated views with supplied design geometry and the walking-distance landmark baseline. Report supported wall area, missing openings, false geometry, physical error and cost for accepted and rejected trials. At Hilgard, two photographs agree on the relative dimensions of 16 openings. Independent city outlines, laser returns and archival photographs still leave absolute wall placement unresolved. Those openings remain outside the campus release. [Controls and results](research/berkeley/automatic-openings/README.md)
4. [ ] Log each trial, sources, per-candidate records, accuracy, coverage, time or observed work and disposition. Freeze the winning generator and evaluator separately, compare against simple methods on a new independent location and expose unresolved data limitations. A universal optimum remains unestablished.

### Physical facade experiments on available camera data

An entrance on Giannini Hall has 458 calibrated terrestrial views. The frozen geographic experiment compares three ways to place the same source shape. On seven landmarks measured separately in a 2014 aerial image, mean horizontal errors were 4.32 m from a map width, 0.57 m from five ground controls and 0.46 m from four directly triangulated stair corners. The latest local Studio inspection file is `build/giannini-views/giannini-entrance-studio.glb`. The earlier airborne wall observations give 0.88 m mean error at ten covered sites. Keep those two geographic grades separate. [Entrance model, physical controls and replay](research/berkeley/giannini-views/README.md)

The reusable camera-selection and stereo methods can run without asking an agent to sculpt each building. At this entrance, better angles recovered the two front windows and door; 15,967 source tracks gave the same verified opening count as 4,111. The guarded stereo pass added 22.17 m² of surface and 164 held sites within 25 cm. It still introduced five premature intersections on 1,452 held camera rays. Keep candidate refinements conditional on coverage, independent geometry and their own free-space grades. Where cameras are absent, 466 tested airborne wall patches provided only one 12 cm triangle. [Opening selection](research/berkeley/giannini-openings/outcome.md) · [Depth and occlusion grades](research/berkeley/giannini-depth/README.md) · [Campus airborne limit](research/berkeley/wall-relief-transfer/README.md)

A geographic transfer applied the frozen stereo decoder to a 12 × 8 m wall at another site. Independent scanners corroborated about two thirds of newly covered positions to 5 cm while finding different sightline obstructions. On the worse viewpoint, the extra faces blocked 309 previously clear measured beams. A cleaner planar candidate at Giannini recovered 455 of 3,102 sites within 5 cm versus 1,294 for guarded stereo. Use the two methods as measured candidates; automatic promotion still requires a physical accuracy and occlusion check on new evidence. [External wall](research/transfer/giannini-stereo/README.md) · [Berkeley structural baseline](research/berkeley/giannini-planes/outcome.md)

**Facade experiment decision.** For Giannini's two windows and central door, the lowest tested supervision budget that preserved opening outlines in both independently labeled photos was 32 points on one calibrated image. Its 77 triangles use depths from the original multi-view capture. On the fresh oblique view the 32-point model scored 2.48 px mean opening-corner error, the 70-point control 2.83 px, and four outer marks plus detection 22.20 px. The 70-point model gave the most complete structure and the better rear corners; guarded stereo retained the most samples within 5 cm on the shared portal footprint. All structural variants had zero of 11 older-flight sites within 25 cm in the campus frame. Keep these as separate generators for measured relief and assisted structure. The campus compiler retains its verified geometry outside these inspected assets. [Assisted reconstruction](research/berkeley/giannini-portal/README.md) · [Supervision trial](research/berkeley/giannini-portal-budget/results.json) · [Fresh camera](research/berkeley/giannini-portal-budget/fresh-camera.md)

**Transfer requirement.** A second test of the 32-point method needs a different building with compatible openings, calibrated pictures, metric alignment and independent views or a ground survey. The ETH3D test wall supplied a different arched entrance with a fanlight. California Hall's camera reconstruction has uncertain metric scale. Both are useful for their recorded tasks. Neither supplies a measured cross-building result for this three-opening model. [ETH3D entrance inventory](research/transfer/eth3d-facade/a-labels.json) · [California Hall camera and scale checks](research/berkeley/citric-views/README.md)

**Research round verification.** The isolated replay regenerated all four reduced-supervision GLBs and the complete score file byte for byte. Both independent camera-42 projections agreed within 10⁻⁸ pixels. The full Python suite passed 133 tests. Reopening the campus v4 GLB verified 1,030 meshes, 1,539,314 triangles and 115 shared terrain edges. All 68 campus GLBs and the 14 study GLBs in the W10–W13 comparison passed Khronos validation without errors or warnings. The separate Giannini comparison opened in Studio at 0.28 m/stud. [Experiment and replay commands](research/berkeley/giannini-portal-budget/README.md) · [Study mesh checks](research/berkeley/giannini-views/comparison-validation.json) · [Studio measurements](research/berkeley/giannini-portal/studio-comparison.json)

### When to run the final Arnis comparison

The final comparative rubric is deferred until the generator, refinement policy, inputs and scoring thresholds are frozen. The prior 11-building Arnis pilot and all inspected Berkeley views are development evidence. Use a new capture or held-out geographic block for a blind final result. Keep connected parts of the same physical building in one split.

1. Compare the first output of the frozen Worldblox generator with the first output of a pinned, documented Arnis profile, using identical supported source inputs and geographic bounds. Report any unavoidable source differences. Report the native physical scale separately from errors after geographic registration.
2. On identical inputs, compare Worldblox before and after optional local agent refinement. Log all calls, wall time, cost, unique feature edits and repeat visits. Development-time changes to the shared generator are recorded separately and amortized across regions.
3. If claiming an advantage under refinement, give both generators the same development references, editable scope, compute/agent budget and stop conditions. If a comparable Arnis refinement adapter cannot be built, restrict the conclusion to Worldblox's own before/after improvement. A separate best-available-data system comparison can demonstrate the final experience with the different inputs disclosed.
4. After freezing all outputs, run the same read-only grader on anonymized model versions using identical survey locations. For visual grades, also fix street-level camera poses, lighting and render settings. Score native scale, footprint, roof height and coverage, terrain, paths and independently registered facade details. Keep absent ground truth ungraded and report missing geometry at observable reference sites. Keep specialist/manual landmarks separate from fully automatic buildings. Release denominators, per-region results, misses, regressions, evidence dates and operating costs alongside any weighted score. Record the rubric and acceptance thresholds before opening any final reference. If a team uses a final result to revise a model, that case becomes development evidence and a fresh holdout is needed for the revised model.

### South Hall exterior experiment

**Goal and acceptance.** Produce a standalone metric Roblox model of South Hall that can be inspected from all four sides and at the entrance. Include a metric baseline, comparable renders, portable materials, and a record of observed detail and estimates.

**Constraints and decisions.** The 2021 survey, OSM and selected photographs inform generation. Reserve the 2018 HOUYIMIN east photograph and earlier LiDAR for assessment. Provide materials and actual exterior geometry within Studio's per-mesh limit. The exterior has no modeled interior. South Hall annotations belong to this landmark experiment; campus-wide rules require a separate test.

1. [x] Inspect available surveys, source views, roof outputs and registrable facades. Record the source split and metric frame before scoring candidates.
2. [x] Built the roof and all four elevations, recessed openings, entrance trim, stairs and railings. Compared the source photographs, the original shell and the textured candidate.
3. [x] Exported the baseline and candidate and checked the independent flight and photo. Both GLBs passed Khronos validation with zero errors or warnings. The final 58 meshes were visible in a separate local Studio place; Studio reported 174,084 triangles and the expected dimensions.
4. [x] Recorded matched-camera renders, commands, measured improvements, estimated details and model paths in the [South Hall experiment](research/berkeley/south-hall/README.md).

- [x] **Milestone 1a — Freeze the Berkeley grid and evidence.** Inventory all 66 positions. Reserve contiguous blocks, independent photo sessions, and stable roofs from the [earlier USGS survey](https://www.fisheries.noaa.gov/inport/item/58957) for evaluation. Check acquisition dates and align stable ground across surveys.
- [x] **Milestone 1b — Build the handwritten baseline over the complete rectangle.** Export and reload a metric fixture. Render the entire grid, retain a coverage map and report per-feature errors. In-Studio scale confirmation is tracked under 1d.
- [ ] **Milestone 1c — Evaluate agent changes.** Compare [Arnis Roblox](https://github.com/adpena/arnis-roblox), the handwritten generator, equal-trial random search, and the agent-improved generator. Give the three project variants identical evidence and budgets. Compare roofs with [City3D](https://github.com/tudelft3d/City3D) on buildings with suitable inputs.
- [ ] **Milestone 1d — Deliver and inspect the complete Berkeley grid.** Import the best validated variant into Studio and run the campus-wide acceptance checks. Deliver renders and the report, including unresolved errors and source attribution.
- [ ] **Milestone 1e — Grade street-level fidelity over the whole selected grid.** (1) Inventory exported buildings, registered facades and mapped road/path segments across every tile. (2) Sample the exported surfaces along every in-bounds mapped centerline and report missing geometry, source gaps and ungraded details per location. Check short routes, tile boundaries, and missing evidence. (3) Test source-backed generator corrections against the baseline. (4) Collect independent street-level viewpoints and grade candidate renders for visible entrances, silhouettes, street edges, and props before accepting a tile. Jobs with missing evidence stay open. Repeat across street segments and ordinary buildings as well as landmarks.
- [ ] **Milestone 2 — Measure geographic transfer.** Freeze the rules for Rotterdam and Tokyo, running each once with global defaults and once with [3DBAG](https://docs.3dbag.nl/en/delivery/webservices/) or [PLATEAU](https://www.geospatial.jp/ckan/dataset/plateau-13101-chiyoda-ku-2025). Test a Nairobi block, French cropland, Greenland ice, and open Pacific water. Track supplied versus reconstructed geometry. Use [Building3D](https://building3d.ucalgary.ca/benchmark.php) for external roof comparisons under its published protocol.

The fixed-budget terrain fitter reduced p90 ground discrepancy on eastern Berkeley from 12.99 cm to 11.52 cm and in Rotterdam from 16.39 cm to 13.32 cm. The compiler offers it with `--fit-ground`. The full build and held-out comparisons show where walking surfaces still conflict. Shared roof refitting improved regional mean error while leaving the largest eastern failures unresolved. The Tokyo and Osaka withheld-window tests show which repeated patterns transfer across buildings. [Terrain measurements](research/terrain-fit/README.md) · [Roof experiment and capture dates](research/berkeley/roof-residuals/README.md) · [Window completion](research/transfer/tokyo-openings/README.md)

## Decisions and tradeoffs

### Reproduce South Hall's workflow across campus

**Goal.** Run one evidence-based evaluation on the exact campus export and try the multi-view workflow on a second building. A feature or surface can have measured scale while its appearance remains unverified.

**Requirements and acceptance checks.** Account for every manifest tile and feature, verify the assembled geometry in meters, separate map consistency from independent surveys, and attach photo measurements only to the asset and visible facade actually graded. Produce work packets for the next generator/reviewer round. Keep the South Hall Studio preview and source campus intact.

**Approach and implementation checklist.**

1. [x] Bound the assembly, sources, placements, license metadata and the Hilgard construction/holdout capture split. The selector screened 2,541 camera records without loading their pixels.
2. [x] Measured the final combined GLB over all 66 tiles and 400 building features. Compared grass, canopy, routes, earlier-flight heights and sparse facade evidence. Ran missing-reference and empty-region transfers.
3. [x] Ran COLMAP on all 20 frozen Hilgard construction photos. Four views formed a 134-point component in arbitrary coordinates. The trial did not qualify for a metric building replacement. A separate Dutch survey transfer generated 17 measured shells without photo selection.
4. [x] Produced 466 asset-bound work packets and a 96-frame shortlist. The [regional guide](research/region-to-roblox.md) records replay commands, measured corrections and outstanding facade coverage.

**Constraints and tradeoffs.** Preserve capture-session and geographic holdouts. Rank work by available evidence and observed error. Asset hashes keep old grades from transferring to edited geometry. Public-photo quantity alone does not establish camera pose, visibility or scale.

The WorldCraft idea adopted here is agent feedback on a reusable program. Existing work already covers playable maps, airborne campus reconstruction, and procedural facades. The claim to test is improved accuracy on unseen places at equal rendering cost. If the handwritten generator wins on validation, it remains the release version. [WorldCraft](https://www.worldcraft.gg/) · [Arnis wall generator](https://github.com/adpena/arnis-roblox/blob/ff7984f990336da1d9f303d54b3f2e223bfdab35/rust/crates/arbx_roblox_export/src/wall_surface.rs) · [Berkeley airborne reconstruction](https://www-video.eecs.berkeley.edu/~avz/aironly.htm)

## Verification and limitations

An earlier exploratory fit on withheld patches from one flight reduced median roof-height error from 0.71 m to 0.20 m at South Hall and from 0.66 m to 0.09 m at Wheeler. South Hall’s 90th-percentile fitted error was 1.68 m. Those experiments predate this repository. The implementation now produces and validates the entire Berkeley rectangle. It uses aligned local metric coordinates and direct point-bin/triangulation routines. The higher-resolution source pipeline and map adapters have shipped for this area. Global S2 indexing, worldwide high-resolution facade coverage, and formal cross-city accuracy comparisons remain planned.

**Observed pilot results.** The assembled scene contains 926 meshes, 1,175,162 triangles and 400 unique mapped building or building-part IDs. Of 402 clipped exterior pieces, 395 use airborne return heights and seven use priors. The 2021 surface covers 99.57% of the 1 m evaluation cells. Reviewers inspected the baseline overview and landmark renders against the source evidence. Registered observations recover 12 distinct windows and a 171.95 m² wall patch on South Hall. The two source images share one 2013 capture session and controls were selected with assistance. Independent opening precision and recall across campus remain unmeasured.

| Check run | Observed outcome |
| --- | --- |
| Three rounds × six Codex proposals through OpenEvolve | One rule frozen on 17 western roofs. On 11 eastern buildings the agent median was 0.271 m, p90 1.806 m. The seed gave 0.280 m and 1.848 m. Random search led on the building-weighted score. |
| Earlier exploratory Arnis pilot, 11 buildings | 807 common airborne reference positions. Median height discrepancy was 0.27 m for Worldblox and 3.71 m for Arnis with different source inputs. |
| Two full command-line builds with the frozen program | 138 outputs were byte-identical, including the assembly, 66 tile GLBs and 66 height grids. |
| Walking-scale GLB reload and Khronos validation | 996 meshes across the 66 tiles, 1,423,318 triangles, 115 exact terrain seams, zero topology defects and largest mesh 18,936 triangles. All 68 GLBs passed with zero errors or warnings. The new assembly awaits inspection in Studio. |
| Walking-scale paved surfaces | Of 19,263 sampled centerline positions, 112 remain below the terrain, on steps and bridges. At 109 paved tile edges the unmatched area was 0.104 m² at 1 mm precision. |
| Geographic transfer | Four-tile Nairobi and Pacific regions generated and verified. Elevation/land-cover adapters also acquired small French cropland, Greenland ice and date-line-crossing ocean samples. On two Rotterdam blocks, preserving the supplied 3DBAG shape performed better than applying the frozen Berkeley fitter on 53 scored roofs. The second block was fixed before grading. [Paired roof measurements](research/transfer/rotterdam/README.md) |
| City3D external control | Compiled the upstream solver. The 11-building and single-building solver trials reached their wall-time limits without exporting a mesh. A numerical City3D comparison remains open. [Run details](research/berkeley/city3d-run.md) |
| Roblox Studio | The full local scene opened in Studio. The imported model measured 5,593.35 × 2,893.77 studs horizontally with 926 anchored meshes and 66 ground tiles. The initial street-level inspection found sparse facade detail. |

For 1e, the grid inventory and route audit are repeatable. Source-backed corrections added mapped doors, walls and South Hall’s stereoscopically fitted entrance. Two wider comparisons remain open: verify facade fidelity against independent ground views. Doubling the terrain resolution improved 90th-percentile error on exposed ground by 2.85 cm with 3.87 times the terrain triangles. Keep the current resolution until selective refinement is tested. [Source assessment](research/berkeley/source-assessment.md) · [Native Roofer benchmark](research/berkeley/roofer/README.md) · [Paired roof and street measurements](research/berkeley/ground-roof-evaluation/README.md)

### Accounts and API keys

The selected public Berkeley inputs require no paid key. A Roblox creator account supports manual Studio import. Use one [OpenRouter key](https://openrouter.ai/docs/api/api-reference/api-keys/create-keys) with a $50 lifetime limit for the offline agent experiment. Approved [Hugging Face benchmark access](https://huggingface.co/datasets/Building3D/Building3D) is needed for programmatic access to the gated academic dataset. A [Roblox Open Cloud key](https://create.roblox.com/docs/cloud/guides/usage-assets) is optional for later upload automation.

### Walking-distance procedural experiment

Use the verified campus v4 assembly as the control. Generate upper-floor facade bays only on exposed walls of suitable mapped buildings and rail geometry on mapped outdoor stairways. Floor counts and rail presence are observations; bay positions, frame sizes and unspecified rail sides are modeling assumptions. Keep the original inputs and comparison meshes local. Check actual geometry, counts, bounds, export validation and matched walking-height views before choosing a candidate. Record failures in the trial ledger.

### Base generation and training experiment

The next base-geometry trial predicts a missing building height from globally available footprint measurements. Hold out entire regions, then export the Berkeley campus and compare its actual meshes against external measurements. Keep map-supplied heights and floor counts. Test an inexpensive learned prior before considering a larger model. [Protocol](research/transfer/global-height-prior/README.md)

P17 and P18 complete for the tested boxes. Footprint-only learning degraded Berkeley heights. Pretrained satellite estimates improved the median on 22 comparable buildings. Keep the latter as a noncommercial research variant. The walking-height render still shows blank walls. Prioritize locating observable roof planes, pedestrian edges and canopy extent before training a detail model. A model learned from geospatial labels needs held-out cities, an abstention rule and comparison against the current meshes. [Source coverage and P18](research/transfer/global-atlas-heights/README.md)

P19 repaired artificial corners where a continuous pedestrian route is split into ways. Check split-versus-unsplit geometry and distinct levels, run both ordinary builds, probe actual exported pavement and compare identical walking-height renders. The first candidate failed Berkeley topology verification; the revised candidate passed for both regions and the regression suite passed 138 tests. See the [trial ledger](research/TRIALS.md).

P20 implemented a footprint-based dome profile for whole mapped convex outlines. Verified both Berkeley examples through actual GLB roof intersections, two independent-of-generation airborne acquisitions, matched walking-height renders, and the regional mesh verifier. Absolute roof height remains unverified. The Nairobi build retained its previous assembly hash. [Results](research/transfer/global-source-audit/domes-grade.json)

P21 reopened four mapped pedestrian passages below attached canopies. Tested the 66-tile campus against six mapped ways at 99 actual mesh positions, with a fixed pedestrian view. Roof thickness and clearance are estimates; the solid occupancy and mesh topology checks passed. [Trial measurements](research/transfer/global-source-audit/path-canopies-grade.json)

P22 incorporated mapped stair rails into ordinary tile generation and checked the exported metal against pavement on 118 campus stairways. Three multilevel placements remain unresolved. The selected walking-height view uses the mapped two-sided flight. [Trial measurements](research/transfer/global-source-audit/stair-rails-grade.json)

### Outdoor world feature coverage

Maintain the [world feature inventory](research/transfer/world-feature-inventory/README.md) alongside the building fidelity experiments. It covers terrain, water, vegetation, farms, buildings, public and commercial spaces, mobility and accessibility, grade separation, public furniture, industrial and coastal infrastructure, and regional appearance. For each bounding box distinguish mapped, generated, mesh-verified and independently measured features. P23 checked door thresholds against generated paths and stairs. P24 audited Berkeley and Nairobi and verified 40 mapped Berkeley bollards. Prioritize curb and retaining-wall geometry, facade and roof evidence, then repeated outdoor objects. Keep the generation milestone separate from dynamic gameplay.

P25 tested oriented retaining-wall terrain adjustments and a stair-protected variant using globally available inputs. Both remain experimental. The next wall geometry test should preserve a breakline in the terrain mesh and independently constrain the grades on both sides while maintaining mapped pedestrian connections. [Campus trials](research/transfer/retaining-walls/README.md)

P26 constructed explicit retaining faces on the mapped high side and checked both survey accuracy and neighboring stair exposure. The trial improved visible geometry without burying treads; actual wall heights remain poorly constrained. See the [paired campus results](research/transfer/retaining-walls/paired-breakline.json).

P27 generated 20 material-tagged linear benches and verified the exported seating at 405 campus stations. The placement rules retain bends, cross-tile stationing and source materials. Closed and compound seat/barrier geometries remain open. [Results](research/transfer/world-feature-inventory/linear-benches-grade.json)

### Shared pedestrian passage generation

Use the normal global-source build to render mapped pedestrian passages, covered steps and paving relations at ground level. Use shared OSM nodes to connect qualifying approaches, retain roofs and report estimated ceiling heights on each affected building. Keep the regional-evidence replay on its original parser for historical comparisons. Acceptance checks cover complete Berkeley and Cambridge assemblies, all individual tile GLBs, low roofs, grade-separated exclusions and the source multipolygon case. This validates reproducibility of P34. Independent measurements of clearance, portal profiles and finishes remain open.

P43 retained the satellite height blend as an experiment after the frozen rule raised median Oakland error. P44 added mapped above-ground pillar hydrants to the ordinary compiler and verified metal at all 24 qualifying campus positions. The 66-tile export passed the mesh verifier. Hydrant dimensions and appearance still need independent observations. [Trial results](research/TRIALS.md)

P45–P46 tested crossing widths on the assembled pavement. The mapped-curb rule reduced median campus discrepancy, with two regressions where asphalt ran continuously well past a curb. Resolve those junctions and independently check grades before promotion. [Measurements](research/transfer/world-feature-inventory/curb-width-all-meshes.json)

P47 tested terrain-following low-relief paving, retaining stripe clearance at all 72 matched marking samples. The full export and fixed view show reduced road-edge relief. Keep this setting experimental until thresholds, route transitions and regional transfer are independently checked. [Pavement probes](research/transfer/world-feature-inventory/pavement-relief.json)

P48 opened an explicitly mapped roof shelter over two mapped benches and preserved its original roof top at all 771 sample points. The full Berkeley export passed mesh verification. The supports use a documented dimensional prior. [Trial readback](research/transfer/open-shelters/berkeley.json)

P49 separated a building-type height prior from inferred architectural detail on Berkeley's two mapped greenhouses. Both lower variants improved height errors, but the estimated ridges worsened centered roof-shape error on both survey dates. Keep the greenhouse variants experimental pending independent transfer. [Measurements](research/transfer/greenhouses/results.json)

P50 tested a four-bin floor-count prior trained outside California. Berkeley's roof-height errors improved, including at the fixed footway view of Giannini Hall. Oakland tail errors and the individual training-city holdouts preclude adopting a worldwide default. Facade geometry remains unresolved. [Full trial](research/TRIALS.md)

P51 tested whether mapped storeys locate facade openings. South Hall and two Japanese city selections showed that rows can look plausible while missing actual window positions. Keep floor-count-only window placement in diagnostic previews. [Results](research/transfer/window-rows/results.json)

P52 tested symmetry inferred from measured opening pairs as a way to reduce per-window annotation. South Hall's reloaded campus diagnostic recovered 8 of 34 masked reference centers with four unmatched extras. The two-city experiment showed strong dependence on available anchors and whether gaps were contiguous. [Regional measurements](research/transfer/anchored-facades/results.json)

P53 added tagged ground-level railings and barred fences to ordinary generation. The 66-tile Berkeley and 12-tile Cambridge meshes retained rail continuity at the sampled locations and clear mapped gate gaps. Source placement and estimated member dimensions are documented separately. [Trial log](research/TRIALS.md)

P54 generated bicycle stand geometry from mapped rows or narrow areas and capacities in Berkeley and Cambridge. The GLB checks cover stand crowns and openings. Individual stand positions and the supporting pavement are still unverified. [Measurements](research/transfer/world-feature-inventory/berkeley-bike-stands.json)

P55 traced green under the racks to coarse land-cover coloring. The three proposed stand strips agree with the campus street layer in location but cover only a fraction of its local width. Continue with connected pavement boundaries; exact finishes and extent need separate evidence. [Transects](research/transfer/rack-surfaces/transects.json)

P56 tested connecting rack support to neighboring paved routes. In the three Berkeley neighborhoods the best variant recovered 321 additional reference-street sites, with 19 new landscape conflicts concentrated at one row. Similar route alignment alone did not distinguish the failure. [Full mesh measurements](research/transfer/rack-surfaces/connection-results.json)

P57 graded procedural path junction widening across the full campus. Rounding increased reference-street coverage but also paved substantial mapped landscaping. Local border evidence is still needed before accepting the wider treatment. [Results](research/transfer/path-junctions/results.json)

P59 tested signed sidewalk placement on tagged streets, learned a road-edge offset and checked it on held-out streets, Oakland centerlines and Berkeley municipal curb ramps. Sidewalk-specific evidence and general street polygons favor different placements. Keep the estimator experimental pending width, elevation and connectivity checks. [Measurements](research/transfer/sidewalk-bands/results.json)

P60 tested same-street measurements for sidewalk offsets. Median centerline error improved in Berkeley and Oakland, while Berkeley's 90th-percentile error increased and 29 modeled components remained isolated. Keep the default unchanged pending route and elevation checks. Track the rest of the static exterior using the [world feature inventory](research/transfer/world-feature-inventory/README.md), with mapped, generated and independently checked counts kept separate.

P61 traced 85 mapped entrance-to-crossing routes and located stair treads under the exported terrain. Fitting tread and rail centers to the delivered ground improved both centerline coverage and landing transitions. Raising the entire tread to its highest corner cleared the terrain but worsened landing transitions. Next test localized terrain cuts with both landings anchored, using the same five-strip stair probes, route samples and fixed camera. [Measurements](research/transfer/entrance-routes/stair-readback.json)

P62 exposed the sampled treads across the campus GLB by cutting terrain and grass to their modeled footprint. The full-length cut worsens some transitions at the outer edges of landings. Keep this experimental until landings fit the cross-slope and the Studio surface agrees with the delivered mesh. [Trial and transfer measurements](research/TRIALS.md)

P63 found that gently distributing a height correction over a level-tread flight improves many junctions. It also increases some tread-to-ground clearances and leaves a 1.42 m mean flight-rise error against 119 independent Berkeley LiDAR pairs. Next test mapped step count and incline direction as joint constraints on the flight and adjoining ground. Grade total rise, landing continuity, side clearance and geometry per changed flight. [Independent reference and tag screen](research/transfer/entrance-routes/landing-flight-survey.json)

P64 tested count-derived stair climbs in full exports. Adjusting nearby shared terrain posts while protecting building footprints retained most landing continuity and lowered measured rise error. Four additional mapped ways supported a disjoint check. Prioritize a transferable high-resolution terrain source for larger corrections, and keep verifying adjacent buildings and approaches. [Measurements](research/transfer/entrance-routes/count-original-flight.json)

P65 rebuilt the campus with separate bare-earth and above-ground measurements. On 31,148 paired Berkeley roof sites the measured-surface build reduced mean elevation error from 5.25 m to 0.93 m. Use this export as the terrain and massing comparison for facade work. Check roof edges, wall relief and openings separately, and retain the landing-width regression as an open issue. [Two-region trial](research/transfer/terrain-resolution/README.md)

P66 verified path-anchored doorway recesses in Berkeley and Cambridge. Four Berkeley skylight solids lowered aggregate elevation error, but two worsened individually. Before promoting skylights, test an acceptance rule using the existing roof, surrounding grade and newer survey only, then evaluate on fresh sites. Continue using the [world feature inventory](research/transfer/world-feature-inventory/README.md) to track missing exterior features and distinguish mapped locations, actual exported geometry and independent accuracy.

P67 traced every buried panel sample to one existing building shell. Bulk outline translation also degraded one independently tested edge. For roof-mounted fixtures, test reconstructing the parent roof with fixture returns masked before adding the mapped child. Grade both roof heights outside the outline and panel visibility inside it. [Probe and alignment results](research/TRIALS.md)

P68 removed buried panel samples on the tested host by fitting the roof without its mapped fixture returns. The surrounding roof improved against independent LiDAR. Global transfer and Studio appearance remain unverified. [Host comparison](research/transfer/mapped-skylights/host-results.json)

P69 tested a photo-free roof correction on measured Berkeley and Cambridge exports. Same-flight spatial validation selected 19 Berkeley pieces, of which 11 regressed on an older independent survey. Retain P68. Future improvements should target evidenced wall and eave structure or repeated-flight agreement before modifying more roof heights. [Results](research/transfer/terrain-resolution/local-roof-grade.json)

P70 corrected the Senior Hall roof spike using raw last returns and local plane support. Three test buildings improved against independent planar returns. Next test the unchanged procedure on buildings selected independently of visible errors, including low-density inputs, curved roofs and vegetation-heavy sites. Keep roof and canopy geometry and their evaluation targets separate. [Trial](research/transfer/return-roofs/grade.json)

P71 transferred planar last-return fitting to 20 independently selected Berkeley features. Preserve the measured control roof when candidate observations fall through to a height prior. Nineteen improved on planar reference points and one retained its control geometry. Next measure scene-wide coverage and cross-region performance, and evaluate exterior walls separately from roofs. [Transfer trial](research/transfer/return-roofs/transfer-summary.json)

P72 extended the P71 roof procedure to every footprint in the campus grid and changed 350 building shells. P73 improved the pooled score using first returns where planar observations are missing, but reintroduced part of the Senior Hall roof spike. Inspect gaps using pulse multiplicity and cross-gap plane agreement before adopting the fill rule. Facades and walkway-to-ground joins still need separate walking-scale validation. [Full-campus measurements](research/transfer/return-roofs/campus-summary.json)

P75 retained the cleaner Senior Hall roof and brought campus planar height MAE to 0.496 m by conditioning gap filling on excess first returns. P76 identified a walking-scale route error: an entire mapped stair way may contain a short flight and a long landing. Test compiling fitted step positions, contiguous landing geometry, rails and terrain cuts from the same profile. Grade actual meshes and wider landing joins against independent returns. [Profile evidence](research/transfer/entrance-routes/tread-evidence.json)

P77 compiles the P76 stair profile into the full campus with its two landings, rail and terrain cut. The actual walking surface improved against independent points, but the upper approach is discontinuous and one post foot floats at a break. Test an approach transition and resolve each post foot against both sides of a drop, preserving measured riser positions. [Mesh readback](research/transfer/entrance-routes/short-flight-grade.json)

P80 joined the measured stair flight to existing approach elevations, seated the rail posts and removed overlapping pedestrian paving. All 25 riser probes and eight rail contacts passed. Maximum upper and lower approach jumps were 1.7 and 3.5 cm. Transfer beyond this single flight requires an independent batch of mapped steps and evaluation of both approaches, exposed risers and neighboring paths. [Trial measurements](research/transfer/entrance-routes/trim-flight-grade.json)

P82 extended measured stair runs beyond the original flight. The campus candidate includes 21 additional fitted flights after rejecting two that worsened landing joins. Six retained flights still had worse elevation error against older returns. Test per-flight evidence for candidate rejection, examine the one remaining large landing jump, and evaluate structures and street features separately from the stair results. [Transfer grade](research/transfer/entrance-routes/guarded-geometry-grade.json)

P83–P84 separated intentional first risers from actual path discontinuities and tested primary-survey landing heights constrained to real approach meshes. P84 restores a flight with zero landing seams over 20 cm on the applied set, but two riser probes fall below 8 cm and seven retained flights worsen on the older survey. Keep both criteria visible. The static exterior goal still needs independent wall-detail work and Studio inspection. [Per-flight grades](research/transfer/entrance-routes/restored-seam-grade.json)

P87 connected shallow masonry treads to generated ground under a map and bilateral LiDAR screen, including overlapping stair cuts. This eliminated all sampled air gaps over 5 cm on the eligible group while preserving tile-edge agreement. Additional walking-scale work should prioritize building side elevations and features without reliable ground-support evidence. [Trial](research/transfer/entrance-routes/junction-support-grade.json)

### Static exterior coverage across regions

1. Inventory the physical details that are actually tagged inside the selection, including secondary attributes such as curb height and material. Verify the exact source snapshots.
2. Add ground-level outdoor waste baskets where the map identifies one. Test source eligibility, physical scale and support on the exported ground.
3. Compare actual pedestrian-height building walls with two independent acquisitions where both have support. Record unobserved walls and unmatched geometry.
4. Record which features are ready to generate, what their dimensions depend on and which have independent validation. Keep runtime simulation separate from exterior reconstruction.

The coverage inventory now records 60 physical attributes across four previously exported regions. The ordinary generator places eligible mapped waste baskets on the generated supporting surface. A fifth region near Kinderdijk exposed a terrain-overlay topology defect at a point contact; the corrected export passes all 12 tiles. The combined Berkeley research build includes the new street furniture and 14 measured wall setbacks; 11 setbacks have no independent observation. Tactile paving remains a separate two-city trial. Unresolved pedestrian approaches, facade openings and appearance still limit walking-distance fidelity. [Regional coverage, data and build reproduction](research/transfer/world-feature-inventory/README.md) · [Wall study](research/berkeley/wall-observability/setback-trial.md)

Test mapped sidewalk-to-crossing joins at degree-two lowered or flush curbs. Use the curved pavement sector from the existing continuous-path rule, check the real Berkeley and Oakland approach tiles, and preserve branches, disconnected elevations and incompatible widths.

P94 verified the sidewalk transition on both exported regions. The full Berkeley research assembly retains 400 buildings and 14 measured wall setbacks and now passes 63/73 sampled curb approaches. Independent curb boundaries and ordinary facade openings remain unverified. The project test suite passed 136 tests. [P94 trial](research/transfer/tactile-paving/README.md#p94--join-the-sidewalk-to-its-crossing)

P95 tests exterior entrances whose approach overlaps an explicitly elevated roof. Screen mapped vertical clearance, rebuild the campus, and probe the threshold, wall, and overhead mesh in the exported assembly.

P95 recovered two mapped covered entrances and verified their generated leaf, jambs, lintel, flanks and canopy clearance in the combined campus export. Two fixed views show separate physical door geometry on the former blank walls. Width, height, appearance and exact frame profile have no independent local measurements. Broader architectural-detail coverage remains open. [Mesh readings](research/transfer/entrance-relief/covered-entries.json)

P96 measures the generated walking surface across the full threshold of each mapped door or sealed entrance recess. Compare a generated-surface height candidate against the ordinary terrain/route calculation and check the actual exported entrance geometry.

P97 selects the fitted tread only with continuous support across the opening and fixes 13 threshold positions across nine Berkeley buildings. Full-campus geometry verification and all 139 project tests passed. Independent real-world elevations for these thresholds remain unverified. [Per-entrance mesh readings](research/transfer/entrance-relief/supported-change-grade.json)

P98 tests mapped column footprints as architectural geometry. Compare heights within and around each footprint against a separate airborne survey; check visible structure, metric footprint and clearance on the campus export before promoting the rule.

P98–P100 recovered two previously absent mapped stone columns in the north part of the campus using measured cross-sections, with a separate survey and within-survey point-source holdouts. The combined export contains 66 tiles, 400 building features, 1,032 meshes and 2,018,874 triangles; no topology defects were reported. Architectural elements without source observations, including most facade openings, remain unresolved. [Column trials](research/transfer/mapped-columns/README.md)

P101 checks ground-level covered colonnades with a mapped open side. Probe the current export along each path, measure the distance to the exposed facade, and test recovering the open walking volume and any observable piers.

P102 verified the fitted gallery floor on the 66-tile export. The east join now differs by 0.87 cm; the west approach still drops 2.16 m. Investigate the approach surface before assigning walkability. Track missing outdoor feature families at the source, parser and exported-mesh stages across multiple regions. [Regional inventory](research/transfer/world-feature-inventory/README.md#walking-distance-coverage-across-regions)

P103 traces each mapped exterior path and short stair at a failed gallery join. Compare the exported pavement against near-floor returns from two survey years at matched stations, recording occluded samples. Check whether adjacent routes are at different levels before changing the terrain.

P103–104 identified two elevated footways and reconstructed their surveyed portions as a local trial mesh. An older flight supported the resulting centerline elevations at 32 probes. Promotion requires resolving the occluded connector, tread joins and full extent of the raised surface.

P105 tests directly observed tread elevations at gallery approaches where a terrain-relative return filter rejected the surface. Compare level, ramp and tagged-step predictions using separate flights; require direct support on both landings and the intermediate tread before accepting the detailed geometry.

P105 measured both west-entrance risers and verified the experimental mesh against five older-flight returns and two held-out primary strips. A fixed camera on the complete campus preview shows a visible unsupported area beside the new stair and missing upper landing. Keep the trial separate from deployable tiles while testing platform boundaries.

P106 grows a two-dimensional landing surface from dense primary-flight returns near measured stair levels. Test the recovered footprint and elevation on a separate flight, measure missed area and inspect the same west-entrance camera as P105.

P106–108 tested three two-dimensional landing surfaces and inspected the west stair from the same camera in the assembled campus. The filled trial covers 198.98 m² with 8.2 cm error across 574 older classified ground points. The measured coverage boundary still produces gaps. The full platform outline, underside and upper connector remain unresolved.

P109 tests multi-date reconstruction of the west landing. Split the sparse flight into three fixed spatial folds. Fit vertical alignment and new surface cells using only training blocks, grade the added footprint on held-out blocks, then render a full-data candidate. Preserve geometry from the dense flight where it already supports the surface.

P109 recovered another 24.96 m² using older-flight support. Three spatial folds checked new areas, but the west connector only has surface at 14 of 38 probes. The approach remains incomplete. Exact physical edges and support of the landing still need evidence.

P110 tests bounded interpolation on short, occluded gallery connectors. Probe the actual exported shell and landing across the path width, measure endpoint gradients, and mask comparable stretches of observed pedestrian paths before accepting any interpolation.

P110 rejected a steep interpolated connector after geometric probing and fixed-camera inspection. P111–112 found competing evidence for the inner gallery elevation. The accepted campus still uses P102 at this location. Revisit with direct independent observations of the hidden floor or another measured approach. These local trials do not establish full-campus walking detail.

P113 evaluates mapped grandstands and bleachers across the full grid. Derive the run direction from footprint geometry, look for repeated stepped cross-sections in the construction flight, compare predicted surfaces and existing campus shells with an older flight, and render matched walking views before promotion.

P114 tests whether flattening each tread in P113 discards measured local tilt. Estimate within-row slope and lengthwise drift from spatially balanced construction returns; compare on exactly the same older-flight locations and fixed views.

P113–114 reproduced physical seating tiers on four mapped campus stands and inspected walking views. The older survey favored the resulting elevations on three stands. On one, smooth geometry scored higher. Require a transferable selection rule and better section joins before promoting the experimental assembly.

P115 pre-registers a local promotion rule for grandstand tiers. Train a tread profile on the most populous construction-flight source strip in each eligible section. Require at least 100 points in other strips, a median height-error gain of 5 cm over the campus shell and improvement over a continuous slope. Score the final reloaded campus across all P114-eligible sections, including those left unchanged.

P116 tests spatial holdouts for gross shell errors when multiple source strips cannot establish a correction. Fit alternate two-metre lengthwise bands and test the complementary bands in both directions. Require repeatable tier fits, at least a half-metre median improvement over the shell in both directions and a lower median error than the sloped comparator.

P117 tests a smooth seating-bank correction for gross shell errors on sections where tier holdouts fail. Fit a robust plane twice using alternating spatial bands. Require each held-out median error below 20 cm and improvement over the original shell above 50 cm before inserting the bank.

P117 packaged the mixed grandstand trial into a full 66-tile campus. Geometry verification passed for all 1,032 meshes and 2,024,958 triangles. Three of four stands improved on the older flight; the fourth regressed slightly. The generator still needs stronger evidence for aisles, railings, seats and uncovered building details.

P118 tests radial tier fitting on curved theatre and stand footprints. Fit a common arc from the mapped outline without using names or older survey labels. Identify repeating radial rises from the newer survey and score the emitted sections against the existing shell and a smooth rake on older-flight points.

P119 tests an inclined curved tread. Keep the same radial sectors and row breaks as P118, fit a common within-row tilt from the primary survey, and grade against exactly the same older returns. Check whether the fitted section is a better approximation than a smooth bowl.

P118–120 generated curved theatre and stadium rows, compared two geometric profiles with the previous campus, split the large solids into exportable parts, and verified their surface preservation. The complete campus includes the earlier straight stands. The radial trial remains an approximation at sector ends and where incline-only fits scored better.

P121 traces the composed campus surfaces at the Greek Theatre and stadium. Test whether the seating alone or an overlapping ground, vegetation or path mesh defines the visible surface, and identify source nodes under the fixed street camera before changing geometry.

P122 tests a bounded subgrade correction under surveyed seating. Lower terrain posts only where their complete sampling neighborhood lies inside the venue, adjacent to fitted sectors. Keep tile edges consistent, compare assembled upper surfaces (terrain and seating) at identical older-flight positions and inspect the original fixed cameras.

P121–123 traced terrain interference and tested broad and confined ground cuts in complete tile packages. The confined candidate kept all sampled upper surfaces beyond the fitted sectors unchanged while removing 64% of the sampled terrain protrusions. Theatre and stadium still have remaining interference and unresolved architectural details.

P124 checks the composed campus for collisions between building shells and mapped pedestrian ways. Sample route centerlines inside footprint intersections, estimate foot elevation from exported terrain and paving, and test the exported solids at body height. Separate outdoor paths, steps, covered routes, layers and access before treating any conflict as a physical obstruction.

P125 tests a mapped ground-level covered loop and attached outdoor approaches. Restrict the candidate to a closed pedestrian centerline inside one shell near its perimeter, with explicit covered tagging and mapped exterior access. Probe the exported solids at multiple widths and body heights, test openings at the approaches, check for survey returns inside the proposed clearance and keep inferred dimensions explicit.

P126 checks for open bays instead of enclosing the covered loop as a tunnel. Require near-horizontal floor returns well inside the mapped upper footprint, returns above head height, and sparse body-height echoes along the same facade interval. Retain unresolved facade spans and test horizontal sightlines through inferred openings.

P127 tests a locally measured walking level at the Evans Hall corners where primary low returns cluster above the terrain model. Change the corridor floor only near supported level patches, audit strip-held-out surface elevations and probe the reloaded shell for remaining obstructions.

P124–128 screened campus paths and reconstructed an explicitly covered perimeter walk at Evans Hall. The P127 preview cleared both mapped approaches and all but three of 4,356 ring probes. P128 left six relative to its adjusted floor. Eight survey-supported openings admit horizontal sightlines. The complete architecture and walkability remain unverified. [Audit and trials](research/transfer/walkway-obstructions/README.md)

P129 tests whether finer sampling of the floor field removes remaining body intersections. Read back terrain, paving and shell-floor elevations beneath three walking lanes; measure adjacent height changes, clearance and overlapping solids separately from construction-field residuals.

P130 tests whether a raised landing can transition gradually into the occluded corridor. Carry supported raised elevations along the mapped loop with a 12% maximum descent from each anchor. Compare predicted and rendered floors, actual shell clearance, reference errors and exterior portal joins. The descent is a trial prior; it is not a measured field slope.

P131 removes P130's hard influence radius, which introduced a new 0.80 m change between neighboring probes. Let the inferred descent meet the local floor continuously, while limiting the inferred level by nearby observed lower landings. Compare the same probes and exterior joins.

P131 integrated the covered ring into the full campus tile package and verified terrain-supported walking heights, headroom and the two portal joins. The route passed the sampled host-shell clearance checks. Its exterior details, unsurveyed slopes and avatar collision require additional evidence.

P132–133 checked repeated upper-wall depths and added mapped linear hedges to ordinary generation. Three of four Evans Hall frontages had independent older survey coverage. The facade model remains experimental. The complete Berkeley hedge package and Cambridge comparison passed mesh readback for 34 mapped features. Continue to track mapped position, inferred dimensions and verified mesh placement separately across all outdoor feature families. [Results and limitations](research/transfer/world-feature-inventory/README.md#p132133-upper-facades-and-planted-boundaries)

P134–136 packaged an upper-wall depth fit on one Evans Hall face. The two other evaluable faces showed smaller gains. Independently evaluate additional buildings and improve geometric regularity where survey occlusion leaves angular artifacts before promoting this research method to ordinary generation. [Trial report](research/transfer/facade-depth/README.md)

P137–139 replaced chipped Evans Hall facade relief with measured continuous bands, tested the same geometric model on Davis Hall, and packaged one validated face on each. Davis retained simpler backing planes after the storey-detail ablation. The research interval boundaries, exterior appearance, source coverage and cross-city transfer remain open. [Evidence](research/transfer/facade-depth/README.md#p137139-continuous-facade-bays-and-transfer-to-davis-hall)

P140–143 replaced the manual Davis Hall height cut with boundaries from connected laser returns and added three observed Latimer Hall ledges to the campus. The evidence is strongest for front-face and ledge-top placement. The physical boundaries behind occlusions, ledge thickness, materials and windows remain unresolved. [Methods and measured tradeoffs](research/transfer/facade-depth/README.md#p140143-measured-facade-boundaries-and-horizontal-ledges)

P144–147 packaged measured recurrent recesses on the Evans west facade. The same detector abstained on all tested Davis and Latimer faces. The full-campus geometry, changed-return denominator, held-out-storey errors, and remaining uncertainty about glazing and appearance are recorded in the [trial report](research/transfer/facade-depth/README.md#p144147-repeated-recessed-panels-at-evans-hall).

P148–151 screened 1,100 pedestrian junctions and recovered a mis-elevated footbridge and its stairs. The general deck-height fit is currently exercised through a research entry point with manually selected mapped paths. Test unseen bridges and handle sparse layer evidence before enabling it by default. [Measured results](research/transfer/junction-elevations/README.md)

P152–157 automatically screened the grid for measurable bridge decks, selected two previously untested bridges, joined them to mapped approach paths, and audited water and bank interference across their widths. The remaining priorities are narrow bank adjustments and transfer to another region with independent observations. [Trials and limits](research/transfer/junction-elevations/README.md#p152157-automatic-bridge-selection-and-joining-decks-to-existing-approaches)

P158–159 tested smaller bridge clearance margins against the same surveyed creek-bank cells. Bank error improved slightly, but water intersected the first deck again. Retain the dry-deck package while testing separate water and ground adjustments. [Paired trials](research/transfer/junction-elevations/README.md#p158159-how-much-of-the-creek-bank-needs-to-move)

P160 split deck clearance by material. The full export passed dense deck probes, but the creek lost 4.02 m² of exposed water near one crossing. Keep the campus reference and require an off-deck channel check for future candidates. See the junction-elevations P160 report.

P161 localized the water deformation to the deck plus a 15 cm transition, recovered the visible creek, and retained dry walking surfaces in the two tested crossings. build/berkeley-campus-outline-water is the preferred bridge trial. Resume campus-wide building detail work. See the junction-elevations P161 measurements.

P162–164 screened 708 campus wall runs for recurring survey bands, tested all mapped footprint faces of four shortlisted buildings and packaged one Weill Hall projection and seven IGI ledges. The second IGI ledge frontage worsened older-survey errors and was excluded. The research export is build/berkeley-campus-igi. See the facade-depth P162–164 report for coverage, denominators and selection limits.

P165–166 tested a rectangular fit on the Weill projection and 60 other exterior wall runs. Two new faces improved in the older survey and one worsened. Keep the rule optional. The packaged Weill outline has a simpler visible edge but its added coverage lacks independent rays. See the facade-depth P165–166 report.

P167–168 packaged Barker Hall and tested flight-strip agreement on six further buildings selected using primary observations alone. The gate missed a large Hildebrand regression and rejected a beneficial Longfellow fit. Keep it experimental; test how multiple depth layers within the same facade cell affect agreement. See the facade-depth P167–168 measurements.

P169–170 separated front and backing depths at Hildebrand and packaged the improved fit into the 66-tile campus. Two other eligible frontages in a fresh 59-segment test supplied no new advantage over rectangles. Continue targeting missing street-level openings and entrances. See the facade-depth P169–170 report.

P171–172 audited existing exterior door geometry and recovered two mapped hillside entrances on upper-numbered floors. The 66-tile build/berkeley-campus-upper-doors package includes Bancroft and Hargrove library doors. No older surveyed ground returns or tagged dimensions at either sill; exterior dimensions remain priors. See research/transfer/entrance-relief/upper-paths.md.

P173–174 corrected roof-color blending on shared building vertices in ordinary GLB export and verified 532 tagged wall triangles plus two upper-floor door assemblies in the research campus build/berkeley-campus-wall-colors. The material inventory found only two explicit concrete tags among 400 features. See the wall-materials report.

P175–176 tested seven recessed bands at Valley Life Sciences. Although two walls improved on independently sampled depth, missing evidence for the slot boundaries and the matched walking views ruled out promoting the grooves. The preferred campus remains build/berkeley-campus-wall-colors. See the facade-depth P175–176 trial.

P177–178 produced 17 photograph-aligned relief bays and 45 crossbars on the Valley Life Sciences north elevation. The campus research export passed 66-tile verification and two matched Blender sidewalk views. Manual registration, entrance reconstruction, and transfer to a second facade remain open. See research/transfer/front-photo/README.md.

P179–181 recovered the three north entrance canopies, photo-derived door bays, and two stair flights at Valley Life Sciences. Older-survey paired height error over 337 stair profile cells fell from 1.46 m to 0.10 m median, with no change in the adjacent forecourt. See research/transfer/front-photo/README.md for trial failures, reproduction and remaining limits.

P182–185 transferred stair fitting to 79 tagged flights. Ten isolated candidates passed construction gates; five improved and five regressed on the older survey. On one integrated flight, replacing the treads and cutting the terrain reduced actual campus mean absolute height error from 21.4 to 9.25 cm at 44 older returns. The fixed view and paved boundary metric exposed integration issues. See research/transfer/front-photo/README.md.

P186–188 localized the terrain cut and built a continuous supported stair flight. The full campus matches the pre-trial paved seam area; 125 of 800 tread probes previously had over 5 cm of air below them, now zero. The 44-return walking-height error remains 9.25 cm. See research/transfer/front-photo/README.md.

P189–191 inspected 841 handrail posts and seated 22 on 17 flights, with GLB readback and fixed cameras. Two aerial surveys did not resolve grip height on the transferred flight. See research/transfer/front-photo/README.md for the eligibility and full-base support criteria.

P192–195 recovered the three diagonal entry grilles and seven fluted piers from the registered north elevation of Valley Life Sciences. Repetition eliminated a false grille on an ordinary window. The candidate adds 3,244 triangles, was reloaded across 66 tiles, and rendered from the fixed campus cameras. Detail depth and cross-building transfer remain unverified. See research/transfer/front-photo/README.md.

P196–203 recovered the Valley roof ornaments and surveyed ledge, then searched 231 cached walls without specifying an absolute elevation. Evans Hall transferred on four faces. The final layered roof edge improved from 1.117 to 0.747 m mean error across 1,423 paired older wall samples; two faces regressed at the 90th percentile. The preferred research export is build/berkeley-campus-evans-all-levels-3. See research/transfer/front-photo/README.md.

P204–208 generated 82 photo-supported framed openings on Evans Hall’s south elevation. On 270 older-survey samples, the wall-depth error fell from 1.178 to 0.890 m. The 66-tile research export is build/berkeley-campus-evans-south-windows. Camera anchors are manual. See research/transfer/front-photo/README.md for replay and limits.

P209–211 transferred window detection to Evans west with a separately registered lawn view. The tower view produced zero detections. The campus export build/berkeley-campus-evans-two-views includes 110 additional windows, passed 220 depth probes, and reduced older west wall-depth MAE from 0.575 to 0.436 m. Two walking cameras still show missing windows and ground-floor detail. See research/transfer/front-photo/README.md.

P212–214 corrected a west window column and recovered nine additional Evans openings from the same photograph. The 119-west-window export passed 238 pane/frame checks. Older-survey mean wall depth error improved by 7 mm while p90 worsened by 2 mm. Replay and holdout limitations are in research/transfer/front-photo/README.md.

P215–216 added support for tagged bench fittings in ordinary generation. In the accumulated Berkeley campus, 72 bench backs gained connecting supports and 25 gained armrest pairs. All 194 contact/arm occupancy probes passed, and two walking-camera comparisons were rendered. See research/transfer/world-feature-inventory/README.md.

P217–219 recovered the full seat footprint at the tile boundary, identified 159 unique seats across 160 mapped point records, and seated 14 suspended legs on 12 benches. The 5×5 sole fit reached 894/896 ground comparisons within 2 cm. See research/transfer/world-feature-inventory/README.md for controls, exceptions and replay.

P220–223 traced a 1.53 m seat gap to a four-metre terrain break. Four construction rules were compared on 530 raw older-survey ground returns. The original/selected mean terrain errors were 0.418/0.180 m. The full 66-tile candidate is build/berkeley-campus-terrace-survey. See research/transfer/terrace-ground/README.md for walking checks, mesh cost and replay.

P224–226 transferred the surveyed terrain fit to 12 regions on ten mapped retaining walls. Fixing triangles underneath paths preserved the terrain at 10,161 circulation probes while older ground-return mean error fell from 0.376 to 0.293 m. Nine locations retain grass floating over the newly lowered soil. See research/transfer/terrace-ground/README.md.

P227–230 fixed the grass contact on a 363 m² lawn and protected pedestrian plazas during the terrain fit. The 2,758 plaza checks all recovered the 16 mm pavement relief. The 12-region grass-plus-ground mean error against the older flight was 0.295 m. See research/transfer/terrace-ground/README.md for comparison, side-band wall evidence and replay.

P231–233 replaced the gray fallback on mapped brick with a metric procedural material in ordinary generation. The full campus now carries the finish on 14 tile meshes; all 7,568 triangle positions were verified unchanged. See research/transfer/paving-material/README.md for the projection failure, held-out color comparison, assumptions and replay.

P234 checked the generated plaza tile in Roblox Studio. Studio rebuilt 29 MeshParts and 48,988 triangles. All four brick surface maps read back byte-for-byte, and the brick mesh retained its 1,616 faces and repeating UV coordinates. The test covers one tile in a live editor session. See research/transfer/paving-material/README.md.

P235 graded 19 building inner rings across the initial and current campus exports. Dwinelle passes all 121 pedestrian wall-position probes but its courtyard view is still blank. The current campus hits 1,444/1,568 wall probes overall, with the misses confined to two sports facilities. See research/transfer/courtyard-walls/README.md for matched views, source evidence and scope.

P236–237 recovered four elevated vegetation patches in Dwinelle using the newer survey and four-band aerial imagery. The full campus candidate reduced courtyard surface MAE from 4.927 to 3.811 m against the older flight at 790 cells. The pedestrian render still shows coarse crowns and blank walls. See research/transfer/courtyard-walls/README.md.

P238–239 tested a 1.08 m inset on one Dwinelle courtyard wall. Ray error fell from 1.142 to 0.302 m on 962 construction-flight points, but rose on the three usable older-flight points. Two acquisition strips also supported centimetre-scale changes with height. The walking views still show a blank wall. Candidate only. See research/transfer/courtyard-walls/README.md.

P240–241 recovered 40 courtyard-window symbols from two Facilities Office floor plans and built recessed geometry on two Dwinelle elevations. Exterior plan-alignment control medians were 0.39 and 0.31 m. All 40 exported center rays reached the inset glass. Vertical placement and window heights are estimates. See research/transfer/courtyard-walls/README.md.

P242 tested separate corner normals on the wall shading revealed by the P241 pedestrian render. Triangle coordinates and recesses were unchanged, but visible bands persisted.

P243 interpolated the original wall surface colors after cutting its 40 plan-derived windows. The same two walking renders no longer show the spurious triangular bands. The current candidate is build/berkeley-campus-court-plan-color.

P244–246 used connected courtyard outlines and triple-stroke window symbols to extract 102 windows across three floors. The level C drawing check matched 34/34 within 0.11 m in plan coordinates. All 102 exported pane depths passed. Lower-resolution input missed one E window. See research/transfer/courtyard-walls/README.md for transfer limits.

P247–248 fitted the courtyard wall finish from one photograph and checked it on a second. Mean normalized RGB error fell from 0.0763 to 0.0366 across six patches. Three photographed pedestrian-level windows show near-centered sash bars; the modeled floors remain unregistered to those apertures. See research/transfer/courtyard-walls/README.md.

P249 registered a walked level-B courtyard segment using 23 level-C hallway controls. The south crossing survives four held-out-corridor fits; the north survives three. Both full-fit locations hit solid walls in the current campus mesh. Wayfinding uncertainty precludes placing an exact door from the graph alone. See research/transfer/courtyard-walls/README.md.

P250–251 verified a survey-supported horizontal rooftop pool against an earlier flight and two fixed camera views in the assembled Berkeley scene. Integration with tile generation and improvement of the adjacent gym envelope remain open. See research/TRIALS.md.

P252 integrated the rooftop-pool rule with ordinary regional tile generation and verified two complete builds, fixed viewing positions and a border regression. Next inspect the Hearst Gym shell responsible for the jagged poolside silhouette. Worldwide use of the measured rule requires a native surface-observation provider at the location.

P253–255 localized a roof discontinuity failure and tested 83 native planes on the gym. The preview restored vertical faces but failed GLB closure and worsened high-percentile roof errors. Next split or snap the planar subdivisions before extrusion, preserving courtyard holes, and test float32 closure and height-break residuals again before adoption.

P256–259 resolved exported roof closure on four buildings. Survey-weighted shared edges improved height MAE and p90 on three, but the fixed Hearst walking views still show implausible triangular walls. The unresolved geometry is the wall between distinct roof levels; fitting shared heights along a sloped triangulation cannot represent a true vertical face.

P260–262 verified actual vertical roof steps in the exported Hearst trial. Held-out step recall reached 35.3%; North Gate regressed under the identical method. Select planar slopes versus terraces per roof region from construction evidence, retaining a separate survey for evaluation. The regular campus generator remains unchanged by this experiment.

P263–267 verified selective planar patches on measured terraces. North Gate improved mean accuracy beyond the ordinary generator, but its p90 error remained higher. The method needs comparison to retaining the original roof on unsupported sections. Blank ground-level exteriors remain a separate, unresolved visual limitation.

P268–270 identified the exact North Gate facade and documented north-facing studio-window evidence. No two-flight wall depths passed. Register photograph features to independent wall/roof control points and check held-out marks before placing 3D openings; the sampled shadow color failed its walking-view check.

P271–273 produced an actual recessed and subdivided casement while retaining more than a metre of photo registration uncertainty. Seek independent control on the same wall (ideally a second camera or a measured elevation); keep this mesh outside the ordinary generator.

P274–277 established multi-view relative dimensions for four North Gate studio-window bays. Absolute camera alignment and repeatable automatic facade correspondence remain open; integrate only after validating against independent surveyed controls or imagery.

P278–280 improved absolute camera-height evidence and recovered measured crosswalk geometry. Fix the intersection road/sidewalk support and seam visible from the fixed camera before merging the marked crossing. Road controls from only one side still leave metre-scale wall-placement uncertainty.

P281–282 verified a local curb-width trial on the campus export. Check intersection corners and conflicting sidewalk polygons before adopting this rule for other regions.

P283–284 traced the visible concrete to a service driveway overlapping Hearst Avenue. Clipping that same-grade overlap cleared the patches in the walking view. Test surface priority on independent junctions and preserve raised crossings, bridges and intentional changes of material before adopting it globally.

P285–286 integrated shared-vertex service-road clipping into build_scenery. Checked all six affected campus service ways in paired reopened scenery extracts and one fixed University Drive view. 162 tests passed. Next resolve the Hearst cycleway material and physical separation from evidence and test walking geometry beyond vehicle junctions.

P287–290: Verified the ordinary generator across 66 campus tiles and tested the University Drive tile in Studio. The optional low-relief build reduced exported walking-surface MAE from 0.277 to 0.130 m on 923 earlier-flight cells. Validate the interfaces to steps, entrances, raised crossings and curb ramps before making it a default; building exteriors remain incomplete.

P291–293 found the lower-paving campus keeps 22/36 mapped entrances within 5 cm across all five threshold probes. At Wheeler, test meshing the surveyed approach and matching door elevation, then recheck boundaries and held strips. No usable near-sill returns at the selected Chávez entrance; leave its plane unresolved.

P294–296 built and reopened a measured Wheeler landing in the full campus. The compact version adds 596 triangles in one tile and brings the widest sampled sill gap to 2.1 mm. A 36-door transfer screen yielded 11 testable doors. Haviland and Magnes merit independent mesh checks; Faculty Club overlaps a mapped stair and requires a stair-specific model.

P297–300 transferred the landing mesh to Haviland and Magnes, checked withheld returns, and isolated the Magnes inferred apron from measured surface. The pilot now has 3 corrected landings. KartaView sequence 1966425 yielded a repeatable upper-window outline, but facade alignment still needs independent controls. Test its wall station and head height before cutting the shell.

P301–304. Camera GPS and road-tie registrations did not localize the Magnes upper window reliably. Independent laser data supported a lower, flat front roof strip; rebuilt it and its raised edge in the campus assembly. Transfer-test the roof-strip rule elsewhere and find independent horizontal controls before adding physical windows.

P305–308 tested the Magnes roof rule at other campus buildings and added an underside-preservation check after one thin shell collapsed. The audited campus passed verification but still shows prominent roof artifacts and plain facades. Next distinguish actual raised roof sections from survey contamination in overlapping building parts, starting with Li Ka Shing; check independent heights and visible geometry before promotion.

P309–311 recovered a separate lower deck and open upper spans at Li Ka Shing and checked them against an independent survey. Next test automatic selection of elevation layers on unseen roofs. The pilot uses a fixed elevation cutoff and recovered only 20 of 52 high returns within 0.5 m. Trial results and fixed camera paths are in research/TRIALS.md.

P312–313 selected Li Ka roof layers automatically and reproduced held-flight height agreement. Seven other roof parts produced no selection. The walking view exposes incomplete frame connections. Next evaluate structural continuity using independent support evidence and find a second independently verified positive site before enabling the rule by default.

P314–316. Endpoint extension adds four independent survey hits but leaves the same five isolated spans. Including early echoes during line detection doubles footprint and worsens the original last-return height metric. Inspect paired echoes and test a surface-plus-frame model, retaining the fixed cameras and evaluating upper and lower visibility separately.

P317–319. Two surveys independently resolve a broad upper layer above the Li Ka roof. A diagnostic sheet raises same-sample upper-first height agreement from 72 to 411 of 494 at 0.25 m tolerance. Paired echoes and missed crossings leave actual openings and material unresolved. Test for spatially repeatable gaps across flight strips and transfer to another structure before enabling the model.

P320–322. Cross-strip evidence did not justify roof cutouts at Li Ka. Locally supported ridge fitting improved independent height measurements at both greenhouses in a verified campus export. Fixed pedestrian views expose blank walls as the dominant remaining issue here. Next evaluate repeatable facade divisions and surrounding paved geometry at walking height.

P323–325. Reconstructed a previously missing 75 m² Oxford wall projection and checked the exported geometry against the earlier survey and two pedestrian views. The older survey does not resolve wall divisions or outer supports. Next transfer the projection search across mapped facade edges with explicit ground, nearby-building and obstruction checks.

P326–330 tested the Oxford method on nine other footprints. Six measured roof-edge patches survived the primary geometry and imagery checks across three buildings. The 66-tile trial passed; held-flight top coverage improved substantially over those patches, but walking views reveal rough joins and blank walls. Validate on untouched sites and compare reconstructed surfaces with the adjacent shell profile before promotion.

P331–334. A frozen roof-edge screen transferred to 12 of 24 new footprints; sidewalk views still show rough edges. Added and evaluated survey-supported joins on five development patches. Next test these joins outside the development set, inspect the worst walking views, and measure where facades and ground-level approaches still dominate visible error.

P335–339. Joined the holdout patches, reduced seven planar meshes while preserving measured coverage, and verified the full export. Foothill has a serious route elevation conflict masked by the top-surface score: only 0.42 m clearance. Next resolve pedestrian level and transitions using connected routes, directly observed ground, and exterior reference views before accepting the Foothill reconstruction.

P340–343. Recovered a continuous upper Foothill surface and improved independent height agreement in the full campus export. Historical site outlines support a possible covered transition but do not identify its floor elevation. Next compare lower-layer and upper-layer path hypotheses against entrance elevations and independently located exterior views, while keeping the incorrect interpolated pavement explicit.

P344–345. Recovered the mapped RSF gallery in the current 66-tile export and checked both fixed views and pedestrian clearance. Next resolve the measured 2.30 m approach mismatch and test the passage rule on another covered route with independently supported floor heights. Foothill route elevation remains unresolved.

P346–347. Registered the west stair and landing to the current grid and confirmed five stair returns within 4.8 cm mean absolute error. The measured landing is discontinuous before the gallery. Keep the full assembly experimental; use the crossing audit to test additional mapped covered passages and investigate connector surfaces with cross-section evidence before promotion.

P348–350. Reconstructed the mapped Evans ring in the textured campus assembly and checked the Haas footway. Evans clears 4,500 body probes but the current concrete rises into the corridor at a crossing with a layer=-1 stair. Trace the responsible concrete faces back to their generating feature and grade the competing elevations before repairing it. The Haas surveys primarily see the roof.

P351–354. Isolated the Evans crossing to all 23 tread components and tested a joined opening against the actual stair and gallery meshes. The candidate cleared both sets of probes but its occluded inner run rises then reverses with 28 cm risers. Test alternate walking-floor estimates along the gallery against the exterior measured descending run and check neighboring elevations before applying the technique elsewhere.

P355–357. A survey-supported 103.20 m terrace now joins the exposed Evans north stair in the full 66-tile export. Independent floor evidence covers only three sectors. The next geometry target is the terrace's outer edge: recover and grade the depth of the covered open sides and actual supporting structures, which still render as an enclosed corridor. The default worldwide build does not yet generate this treatment.

P358–360. Survey pulse directions resolved additional open frontage on two Evans terrace sides and improved agreement with the earlier flight. Four matching vertical face stations recur across the long sides. Next test fitting pier widths and depths jointly against vertical returns and visible-space rays with held-out flight strips. Quantify improvements over rectangle cuts and refuse unsupported shaft dimensions.

P361–364. Fitted Evans pier faces over nine bays with held-strip checks, shared architectural spacing, and a roof-envelope constraint. The independent-flight visibility score improved and RSF correctly yielded no eligible local fits. Next address a second building family or the unmodeled terrace edge and landscape, grading against separate observations before generalizing. Chavez's layer=-1 route is a candidate for testing whether entrance evidence can resolve a covered path under a roof.

P365–370. Reconstructed the Chávez covered footway, two adjoining pavement patches and a ray-supported side opening. Both exterior joins are continuous in three-lane readback; much of the middle enclosure remains unobserved. Next test linked exterior ways on a separate dated building and distinguish observed passage widths and overhead profiles from construction assumptions. The two-portal fit can use connected map geometry when footways split at building boundaries.

P371–375. Exported two adjoining Allston covered crossings and rejected a false host at the newer Undergraduate Academic Building. The dominant exterior elevation fit clears the second route where the pooled slope search retained an obstruction. The actual interior profile, ceiling shape and 15 cm pavement discontinuity remain unresolved. Generalize the research entry point and test sparse-data abstention outside the pilot before enabling it by default.

P376–380. The Allston 15 cm jump disappeared when the probe originated above the complete floor. At Minor Hall Addition, connected measured landings substantially improved floor elevation, but three walking views and a new whole-scene grade found two adjoining building parts still block the level-2 outdoor approaches. Next inspect roof and walkway observations on those adjacent parts and model the shared exposed level across footprint boundaries. Preserve the central roof and recheck the complete approach against every scene node.

P381–386. Four survey-fitted Minor Hall decks now support the 44 m linked crossing with zero body intersections; six mapped outdoor paths matched all 259 qualifying older station elevations. One outer lane still drops at a fifth building's threshold. Resolve the last connection against doorway/landing evidence and distinguish real deck furniture, parapets and vegetation from elevated clutter. Outside this campus there is no transfer test for this deck method yet.

P387–399. A mapped hinged door resolves the final Minor level-2 endpoint. Fitted seven raised edge bands and a measured slab extension beyond the mapped outline. The approximate support layout is visually usable but remains weakly constrained by LiDAR. Next test deck-boundary and door inference on different building families, make qualified methods available through the bounding-box build, and evaluate campus-wide walking views well beyond Minor Hall.

P400 onward. Integrate the walking-deck fit into the standard bounding-box compiler and compare paired complete exports against the older flight. Test both positive and conflicting-surface examples, explicit bridge abstention, and transfer to an independently selected elevated pedestrian district. Keep map coverage, native survey availability and actual visual verification separate.

P400–405 complete. Standard compiler rebuilt three Berkeley decks and the Defoe Place podium in London, relocating mapped paving onto the fitted mesh. With external normalized rasters, London used the same generation path. Verified both packages and fixed walking views, and ran all 164 tests. Current fidelity gaps include bridge-tagged connections, objects above the deck, and the surrounding blank building faces. Next prioritize a shared building-exterior detail pass with independent walking-view evaluation; do not interpret raised path placement as whole-scene accuracy.

P406 onward. Fit protruding façade members from primary survey strips directly in the compiler. Compare exported shell depths on fixed older-flight samples, test Oakland with the same extractor, and render walking-height comparisons. Keep unsupported window locations and semantic labels unresolved.

P406–409 completed the opt-in wall projection experiment. Verified the 66-tile Berkeley mesh and replayed the rule on Oakland. Common-mask mean error improved by 0.164 m in Berkeley. The earlier fixed-thickness rule retained more hits within 25 cm. Most wall details still lack sufficient direct observations. Next evaluate coverage on complete frontages and seek independent evidence of window and entrance positions before extending the method to apertures. Record which streets and façades can actually be scored.

P410–411. Verified 41 mapped path-endpoint recesses in the full survey-textured export. Campus rays and fixed views validate mesh placement. The measured flight errors increased on the assumed depths, so retain the optional visual experiment and prioritize relative wall-to-door offsets or registered street imagery before promoting recess depths.

P412–415. Paired wall strips at the 41 entrance pockets were too sparse to verify door depth. Captured the missing central Sather Gate span in three verified campus exports, measuring both held-out distance and physical support across its tile boundary. Next resolve the lateral bays and the bridge/path discontinuity visible below the gate. Test the route-aligned geometry fitter at an independent mapped gate before integrating it with standard generation.

P416–418. Replaced Sather Road Bridge's 4 m fallback with a 17.35 m classified-survey fit in the full campus trial and tapered both mapped approaches. Paired original/updated walking heights agreed within 25 cm on 115/453 vs 453/453 older ground cells. Next evaluate the independent Wickson crossing as one physical deck shared by two mapped ways, and measure missing edge rails and abutments. Candidate generation must avoid duplicating the same surveyed structure.

P419–422. Validated one shared Wickson deck, four partially observed bridge rails and planar Moffitt geometry in the campus package. Whole-shell replacement substantially outperformed moving the original Moffitt vertices. Next test source-only shell selection on other visibly distorted buildings, including foundations and independently scored eaves; retain attached details and original atlas. Moffitt window geometry and exact bridge ornamentation remain unresolved.

P423–425. Source-only planar selection now works through the compiler on a complete campus. Direct construction-return cells recovered 144 simpler roof volumes; all were checked on older-flight cells and four pedestrian viewpoints. Next resolve contradictions between the map's building levels and historical surveys (especially Anchor House), and investigate the Main Stacks eave regression before expanding replacement to hosts with entrances or attached structures. Current exterior details remain incomplete.

P426–430. Rebuilt Anchor House from dated design evidence in a complete campus export and checked two fixed street views. Seven of 106 mapped multistory sites triggered the reusable height-conflict screen. The repeated-window detector found 70/73 labeled south bays with 48 extra detections. Next test bay alignment constraints on a second building and distinguish subterranean levels from stale surface surveys before considering automated replacements. The drawing-derived facade still needs independent as-built and Studio checks.

P431–434. A contextual classifier and floor-layout constraint retained 70/73 manually labeled south bay centers with four extra, down from 48. Reloaded the full automated-pair variant and rendered both walking views. Exact frame positions degraded substantially using fixed bay dimensions. Next fit individual pane bounds and test unseen architecture before enabling automatic reconstruction in the shared generator.

P435–436. Measured glazing bounds corrected all 30 lost south glass hits at the manually sampled positions in the Anchor campus package. Fine frame alignment remains incomplete. A grayscale edge alternative worsened historical north/west width accuracy despite improving south/east. Keep it experimental. Next compare explicit individual mullion evidence with the current assumption that every frame is centered in a half bay.

P437–439. Verified direct divider placement in the Anchor campus mesh using separate regions of the same design drawings. At identical line samples vertical frame hits increased from 22/359 to 348/359 and horizontal hits from 106/359 to 352/359. Two of seven South Hall photo windows had corroborated vertical lines. Keep this tied to source type. Remaining campus priorities include acquiring broader registered facade evidence and checking less-detailed buildings and walkways at pedestrian height.

P440–444. Screened 383 mapped exterior stairways, corrected two survey-supported stair surfaces and checked the combined mesh, terrain and riser faces. Two fixed walking views and separate 2018 height comparisons support retaining the prototype. Next test estimating tread spacing and landings from construction returns when step_count is absent, then replay the terrain-bed rule on additional routes selected before opening the independent survey.

P445–447. Measured count errors on 85 tagged routes and spacing on 48 with separate flight coverage. Tested the best primary-survey landing candidate, Mosswood Lane, in complete fixed-view campus packages. Preserve explicit counts; the rise estimate improved missing counts but historical height error alone cannot verify exact tread positions. The Mosswood walking view exposes plain adjacent facades and a coarse uphill transition; assess the source of each against the mapped route and independent survey before further visual refinement.

P448–451. Joined the Mosswood Lane stairs to their mapped dirt continuation, verified left/center/right walk samples and scored withheld approach observations plus the older stair survey. The path supports a higher terminal tread but no historical ground points validate the exact joint. Next evaluate stair-to-path discontinuities across the campus, including endpoints with adequate independent survey coverage. Preserve separate scores for physical surface evidence and generated walk continuity.

P452–455. Screened 522 campus stair/path connections, checked the worst 17 against two survey flights, fitted three low approaches and closed visible terminal tread undersides at 23 ends. One approach's older-flight height error worsened despite better join alignment. Keep geometric closure and real-world surface accuracy separate in acceptance checks. The campus-wide building and vegetation detail visible beyond the stairs remains incomplete.

P456–462. Davis House now has five photo-placed openings with verified mesh relief, using manually marked perspective lines and approximate metric anchors. A separate site-independent horizontal-projection detector transferred to 80 other campus buildings using two flights and wall contact checks. See the trial ledger for controlled walking views, sampling limitations and before/after geometry scores. Walking views still need accurate openings across other buildings; the Davis geometry and two-flight coverage do not establish that capability elsewhere.

P463–465. Tested frozen automatic window proposals in original and rectified street views. Neither recovered more than two of five marked openings; retain manual registration/placement in this pilot. Nested predictions did improve two principal balcony divider positions against a separate street photograph. A repeatable brick finish now uses a local image estimate of course spacing on the documented Davis House lower facade. Opening detection and registration on other campus buildings remain unresolved.

P466–469. Used a documented structural elevation and surveyed repetition to rebuild five complete Latimer Hall facade bays, verified the full-campus export against an older survey and inspected two matched walking views. Retain the north-only reconstruction; available southern returns did not support the same fit. Establish transfer of facade layout estimation without supplying a building-specific pitch and address missing ground-floor evidence.

P470–473. The procedural station search recovered building-scale repetition without a supplied pitch. Tested actual horizontal and U-shaped upper surfaces separately before placing geometry. One new facade received six survey-backed balconies. The displaced-geometry control and older-flight checks support local placement. South Hall's rejected wall correspondence and unmodeled openings on the new frontage remain limitations.

P474–477. Measured paired piers and intervening wall panels on the balcony frontage, added estimated upper and lower glazing based on its reference exterior photograph and checked depth across two flights. Tested the overhanging eave rule on other buildings and accepted six distinct spans after full shell-contact checks. Openings and eaves require separate accuracy grades. Photo registration, balcony doors and repeatability across additional regions remain open.

P478–480. Verified the current balcony tile at pedestrian height inside Roblox Studio. Corrected native vertex color transfer and planar normals; all 66 tiles passed offline corner validation and the selected tile passed native geometry readback. Keep walking photographs and source-accuracy grading separate from these export checks. Large areas of the campus still lack verified pedestrian-scale exterior detail.

P481–482. Identified the rounded Art Practice base strips by tracing native camera rays. Corrected planar shading across 27 wall-band groups and verified the complete campus export and two walking views. The available air surveys did not identify the landscaping at this frontage. A registered, unobstructed ground-level view or another spatially resolved source is needed to validate those details.

P483–484. Reconciled the current campus branch with the earlier low-pavement finding on one surveyed frontage. The localized fit reduced older-flight pavement MAE by 13.9 cm while preserving neighboring lawn clearance. Screen additional mapped spans against airborne ground, mesh clearance, adjacent furniture and doorway/stair connections before broader adoption. The photographic identification of the light strip against the building is still open.

P485–486. Applied the pavement-height transfer automatically to 150 spans on 104 campus ways with newer-survey support, older-flight evaluation, and ray checks for newly exposed obstacles. Retain the package as a campus trial. Two fixed cameras reveal that nearby blank wall faces still dominate the view. Prioritize those facades and protect mapped doorway and stair connections in subsequent path trials.

P487–489. Traced the blank street walls to two Hearst Avenue apartment buildings. Resolved a footprint discrepancy on three short east-facing walls at 2225 using measured wall/roof sections. Tests of a whole-building shift worsened the interior roof. Keep facade extent, architectural openings, and verified photographic correspondence as separate checks. Two exterior image sources are now identified for these frontages.

P490–494. Recovered one dated street opening at 2225 in a separate image-assisted trial using stereo, a surveyed crossing and a mapped hydrant. The road controls explain why camera GPS alone misassigned the position. Pairwise corner labeling and current-condition confirmation remain manual. Check transfer to more openings and independent registration controls before using these results in the shared procedural build.

P495–500. From registered real street frames the detector and geometric fitter recovered two window perimeters without manual window labels. Added true inset pockets to a dated campus branch and verified both with rays. The current shortcoming for transfer is obtaining sufficiently accurate camera-to-survey registration and at least three unobstructed views; an adjacent frontage yielded no supported opening. The bulk procedural baseline is separate.

P505 verified one junction repair in the 66-tile campus export. The shared-rule transfer check remains open: screen reentrant wedges using mapped outdoor route topology and emitted pavement alone, then independently grade newly covered street and landscape. [Junction readback](research/transfer/path-junctions/paving-corner-grade.json)

P508 removed coincident asphalt and concrete on the four-way northeast fixture. The archived full-campus replay then showed improvement on 29 of 30 affected footways with identical sampled coverage. A scripted Studio preview showed flicker clear at two of three inspected junctions. The exact archived files still await a standard import check. [Junction material grade](research/transfer/path-junctions/service-overlap-grade.json) · [Replay and Studio results](research/TRIALS.md#additional-static-exterior-coverage)

P509 extended the shared rule to footways that meet a service road at an interior node. All 72 affected footways improved at 62,172 probes with identical coverage. The standard Studio import of the combined P509 campus confirmed scale and South Hall placement. [P509 Studio handoff](HANDOFF.md#next-studio-check)

P510–516 repaired two measured path gaps, reduced remaining overlaps, and added the Campanile, Wheeler Hall's south facade, and fine ground texture. P516 passed export checks across 66 tiles. Restore Sather Gate and the surveyed Sather Road Bridge before the next demo import, then check the walk from Sproul Plaza through the gate. Review the flagged Evans and Hildebrand passages separately. [Latest handoff](HANDOFF.md#latest-campus-and-baseline) · [P516 measurements](research/berkeley/p516-review.json)

### P516 and native Studio integration

Merge the P516 source and evidence into `main`. The native campus should use the shared path rules and mapped ground material. The survey-backed review retains the opt-in aerial texture detail and the landmark replay.

1. [x] Merge the terrain samplers and preserve the ground material used by each build.
2. [x] Verify the mapped texture and junction rules with `python -m pytest -q tests`. The suite passed 184 tests and skipped two.
3. [x] Compile and open the native Berkeley place. The build receipt verifies 66 tiles, 115 shared terrain edges, and zero unsupported facade placements. The viewport assembly is a separate Studio check.
4. [x] Review the staged merge and run `git diff --cached --check` before publishing to `main`.

## Earlier San Francisco compact-place experiment

This experiment produced a separate lightweight city preview. The requested San Francisco generation uses the detailed native workflow below. Its acceptance checks supersede the compact preview checklist.

**Goal.** Deliver the entire city and county in one local Studio place. North Beach is a street-level reference site. The build covers the mainland, bay islands, offshore islands and mapped crossings within the county.

**Requirements and acceptance checks.** Compare output against each component of the official land mask. Inventory included buildings, roads, parks, observed heights and height fallbacks. Decode the shipped payload and check scale, mesh indices, coverage and tile bounds. Exercise local loading, collision and travel in Studio.

**Constraints and assumptions.** Use a single metric frame, 0.28 metres per stud, public source snapshots and original procedural materials. Keep ocean-only space sparse. No Roblox publishing or paid services. Individual facade details inferred from reference families have no per-window accuracy claim.

**Approach and data flow.** County land mask and OSM → metric feature tiles plus source-matched heights and terrain → compact native meshes and fitted facade records → Studio loads detail around the viewer. Keep source dates and evidence in the city recipe.

**Implementation checklist.**

1. [ ] Freeze the boundary, source snapshots, facade profile and reference checks.
2. [ ] Build the citywide tile compiler and runtime. Check sample tiles before the full run.
3. [ ] Generate and decode the full place. Compare building and land coverage with source inventory.
4. [ ] Check Studio loading and walking, review defects, update the city receipt and recipe.

**Decisions and tradeoffs.** Streaming the geometry keeps walking detail local while preserving geographic positions. A citywide overview uses simpler geometry than the street view. The district benchmark can still be built with the original native runner.

**Verification and limitations.** Record measured outcomes in the San Francisco recipe after the build.

### Detailed San Francisco generation using Rohit's pipeline

The requested output uses the existing city-profile streetscape runner and its native MeshPart packager from commit `f561562`, on the merged `main` base `6daeeb0`. The compact citywide experiment is separate. Generation is the acceptance target. Studio walking and gameplay are outside this run.

1. [x] Rebuild the exact North Beach reference selection using the repository command. The 25-tile reference contains 24,028 facade placements, 23,986 recessed openings and zero unsupported placements.
2. [x] Select 390 geographic districts from county land and mapped infrastructure. Preserve one indexed east/up/south coordinate frame, the stock 0.28 m/stud scale, the common OSM date and the ordinary facade fitting step. The North Beach grid district also has a matched native baseline. All 1,146 feature IDs, camera positions and terrain/map sources matched across the two profiles.
3. [x] Run the detailed compiler across all 390 districts and archive the original XML with a shared-frame transform. The final index contains 9,750 tiles, 3,965,914 facade placements and 3,879,215 recessed openings. The standalone FiDi-to-Embarcadero selection adds a directly openable 63-tile place. Its complete native geometry, camera and texture readback passed.
4. [x] Decode and verify the 390 archived native places, compare source manifests and restore all 390 directly openable files. All 20 county land components are covered. The nine northeast districts represent all 4,510 mapped outdoor building and part IDs there. All 4,327 sampled road and bridge midpoints have paving, and 4,324 match the expected material. Maximum terrain mismatch across the 12 northeast district joins was 8.44 mm. The scoped replay passed 194 tests with two skips. The local report, clickable district index, and focused FiDi place are in `build/san-francisco-detailed/`.

## Berkeley high-detail native replay

**Goal.** Refine Rohit's latest full-campus streetscape at walking distance. Deliver a local native place and offline verification for the same bounds and 0.28 m/stud scale.

**Requirements and acceptance checks.** Audit all mapped building features and owned tiles. Measure delivered geometry against available independent observations, protect the source IDs and extents, and check sampled pathways. Existing verified South Hall geometry sets the visual reference. Record which surfaces have measured support and which remain procedural.

**Constraints and assumptions.** The latest verified remote native baseline is Rohit's `f561562` on merged main `6daeeb0`. Keep the current place and any SF work intact. Use cached surveys and validated local geometry. Use existing ground-level photographs to determine the visible architectural features of each individual wall. Keep Roblox Studio closed during this work.

**Approach and data flow.** Reuse the native compiler, add source-matched wall relief and supported landmark/circulation replay, then reopen the packed place for independent comparison. Divide building work geographically and assign additional searches for missing ground views. Match each visible face to surveys, extract its opening and trim shapes, and verify the released geometry.

**Implementation checklist.**

1. [x] Freeze the native baseline, extent, scale, source snapshots and comparison sites.
2. [x] Generate and verify the first campus-wide survey corrections, including the Wickson deck and the measured landmarks.
3. [ ] Reconstruct faces from existing ground photos. Validate opening positions against a second view where available and ray-check the exact native payload.
4. [ ] Deliver the place, comparison receipts and per-building evidence inventory.

**Decisions and tradeoffs.** Use ground photos to place and shape visible architectural details and metric survey controls to place the observations. Record camera date, face orientation, fit error, unseen portions and any modeled depth. Unobserved walls retain the measurable shell and a marked procedural estimate.

**Verification and limitations.** The latest native campus retains 66 tiles, 400 mapped features and 0.28 m/stud. The second photo package established 273 photo-fitted windows, and subsequent builds added separate photo-based entrance and roof corrections. All 58 Bancroft opening probes passed after the roof correction. The Campbell colonnade passed 16,720 interior support probes, 290 exterior path checks and 42 clear bay checks. V7 also includes the Greek Theatre stage, the Giannini southeast portal and five photo-fitted Davis House openings. The V7 package reopened offline with 2,198,561 triangles and 40,467 facade placements. Many exteriors still need metrically registered ground photographs. Studio testing is pending.

V8 adds the Hillside 5 four-plane roof, the Birge roof well and ceramic perimeter, three surveyed eaves and the west Bancroft Steps ground correction. The combined file reopened offline with 2,201,425 triangles and the same 66 tiles. The Hillside roof improved mean absolute error from 64.8 cm to 8.2 cm across 156 earlier-flight samples. All 260 sampled west stair positions remain supported and clear of terrain in the packed data within 1 mm.

V9 adds the Oxford Research Unit canopy, the O’Brien Breezeway eave, 18 individually located campus trees and two Foothill Lot solar canopies. The two canopy fits have mean height residuals of 3.2 cm and 2.8 cm against their 2021 fitting samples. The charger bodies are approximate, and the base pads remain unmodeled. Tree forms use measured locations, approximate inventory heights and survey-supported crown widths. The complete package reopened at 0.28 m/stud. [Berkleaf tree inventory](https://berkleaf.com/about/) · [Foothill charger locations](https://pt.berkeley.edu/ev-charging)

V10 adds the measured Dwinelle roof, the Wheeler south landing and center sill, Spanish tile at Hertz Hall, and 28 more individually located campus trees. Dwinelle roof-height error fell from 2.35 m to 0.08 m on 4,479 earlier-flight samples. Its original collision proxy remains in place. The Wheeler approach reduced the largest gap at the center sill from 23.9 cm to 2.0 mm, with the sill height modeled to match the surveyed landing. The complete 66-tile place reopened offline with 2,232,808 triangles and the original scale. [Hertz Hall campus building survey](https://digicoll.lib.berkeley.edu/record/265182/files/berkeley_space_plan_v2_3.pdf#page=35)

V11 rebuilds Hertz Hall’s gabled roof and lower wings, adds its three recessed south window groups, restores the Bowles roof and Gilman south cornice, and seats Haviland’s north landing. Hertz roof-height error fell from 2.61 m to 5.6 cm on 1,601 earlier-flight points. Both new Hertz building collision parts reopened as closed solids. Bowles fell from 2.09 m to 16.5 cm on 668 held-out points. Haviland paving dropped from 7.38 cm to 3.06 cm error on 58 returns. The full place reopened offline with 2,243,472 triangles. Hertz pane proportions and obscured divisions remain estimated, and the Chemistry Plaza circulation is unresolved. [Hertz Hall exterior views](https://dac.berkeley.edu/wayfinding/campus-buildings/hertz-hall) · [Bowles Hall historic roof documentation](https://npgallery.nps.gov/GetAsset/f922252f-f3d7-4152-8ade-9d61155f5a58/#page=5)

V12 uses one surveyed-roof rule for Donner, Koshland, Hilgard, Lewis, Hildebrand, Morrison and the Faculty Club. All seven reduced roof-height error on the separate 2018 flight. Their eaves, footprint and roof material maps were preserved, as were their existing collision proxies. The northeast paved corner restores the documented missing wedge. The campus reopened offline with 2,265,412 triangles. [2021 LiDAR](https://www.fisheries.noaa.gov/inport/item/71712/full-list) · [2018 LiDAR](https://www.fisheries.noaa.gov/inport/item/58957)

V13 rebuilds Starr Library's 35.49 m south bronze screen. All 120 packed sightline probes reached the new recessed screen, and the existing collision mesh remained byte-identical. V13 also adds Durant's measured west and south projections. The campus reopened offline with 2,310,325 triangles. The screen pattern, backing depth and individual trim profiles are approximations. [Starr Library architect archive](https://twbta.com/work/academic/c-v-starr-east-asian-library/)

V14 integrates 16 parallel building patches into the single campus file. It also rebuilds Stanley's two roof decks, adds the Hesse north cornice, and seats the east Bancroft stair approach. The merge checks each changed native mesh and placement against its original building scope. Four parallel proposals were held because photos or survey controls did not support a reliable attachment. The complete 66-tile package reopened offline with 2,348,176 triangles at 0.28 m/stud. Studio playback remains untested for this pass.

V15 adds 71 surveyed roof surfaces from 131 screened candidates. Weighted mean absolute roof-height error fell from 0.886 m to 0.108 m over 42,595 points from the independent flight. Existing eaves, materials and collision proxies were retained. It also adds 46 inventory-backed trees and the measured Sather Tower approach. All 6,174 mesh buffers and 213 material images in the 66-tile package reopened and passed index, payload length and material reference checks. The place has 2,501,179 triangles at 0.28 m/stud.

V16 merges all 20 second-wave building patches plus the rebuilt Senior Hall, Ludwig's Fountain and the Sather Tower stair support. The fountain height error on 29 held-out LiDAR returns fell from 29.1 cm to 6.1 cm. The Sather support fills 11 riser gaps while all 741 sampled walking heights remain unchanged. The 66-tile place and all packed mesh and image payloads passed offline readback at 0.28 m/stud.

V17 integrates the third set of 20 building patches, the Creekside Center roof, and Hearst Mining Circle's reflecting pool and Rondo II. The six modeled rings come from 2021 LiDAR. Nine of ten held-out older returns are within 20 cm of the packed sculpture.

V18 replaces the Durant landing with the independently supported version and adds Tan Hall's north arcade and the west Chemistry Plaza. The plaza repair clears the two-flight surveyed south path through the volume that had incorrectly represented the underground Giauque laboratory. All 230 sampled stair stations have 1.8 m of packed collision clearance. Mean stair-height error fell from 2.90 m to 3.7 cm on 28 sampled returns. The complete place contains 6,286 meshes and 225 material images, which passed offline readback. The east terrace and Studio playtesting remain open. [UC Berkeley Chemistry Plaza history](https://chemistry.berkeley.edu/node/1963)

V19 merges 20 independently scoped building updates, McCone's south entrance, the Campanile's Mitchell Fountain, the WWII Memorial Pool, the open Morrison–Hertz connector, the Grinnell Pathway bridge and the North Stairs terrain cut. Grinnell's mean height error fell from 80.2 to 9.8 cm across 50 independently flown LiDAR samples. Its packed geometry passed 615 walking probes with no detected overhead collision below 2.15 m. North Stairs retains the existing treads. Visible soil above those treads decreased from 334 to 19 of 540 dense lane probes, and independently surveyed walking-surface error fell from 24.2 to 20.1 cm over 65 returns. The corrected whole-campus route audit found paving at 37,055 of 37,133 mapped centerline samples and terrain above paving at 419 of those samples. That audit checks vertical intersections with packed geometry. It does not exercise Roblox collision or movement.

The V19 place reopened offline with 6,328 mesh buffers, 231 material images and 2,601,937 triangles, preserving the 66 tiles, 400 mapped building features and 0.28 m/stud scale. The east Chemistry route, remaining stair obstructions, unobserved facade details and a Studio playtest remain open.

V20 adds survey-supported terrain relief to 16 stair flights across 13 tiles. The exact native replay reduced soil over the treads from 2,577 to 6 of 4,848 lane probes. On 535 returns from the separate 2018 LiDAR campaign, weighted mean absolute walking-height error improved from 16.7 to 9.7 cm. Ten more parallel patches improved four local stair groups and six building details. The other ten area candidates were held where the evidence did not support release.

V20 also adds the 19.35 m Chemistry Plaza connection beside Latimer, restores the lower east entrance at Zellerbach, adds a surveyed ginkgo near Hearst Mining and separates the Morrison–Hertz post collision from the ceiling. The Chemistry connector recovered all 33 missing walk-surface probes and passed its 970-probe clearance check. The campus centerline audit retained 37,055 route hits over 37,133 sampled points. Locations with terrain more than 2 cm above mapped paving fell from 419 to 338. The place reopened offline with 6,351 mesh buffers, 231 material images and 2,620,376 triangles. Studio playtesting, the farther east Chemistry approach and unobserved building details remain open.

V21 removes Grinnell's duplicate deck, gives the measured deck its timber finish, and rebuilds ten creek trees at their existing stem positions. Grinnell's visible deck error fell from 40.7 to 2.4 cm on 258 classified returns. Mean crown-top error fell from 5.67 to 2.37 m on 697 matched older LiDAR cells. Dwinelle's east plaza has two reconstructed stair flights and a surveyed terrace. Its mean height error fell from 57.6 to 8.4 cm on 998 older survey points, and all 7,990 packed lane probes passed. The separate Valley Life Sciences south steps have 15 risers and four rail lines and reached 4.0 cm mean height error on 197 older returns. Neither case measures exact door thresholds. [Dwinelle entrance and photograph](https://odac.berkeley.edu/wayfinding/campus-buildings/dwinelle-hall)

Six patches from the latest parallel wave add four building details, a northwestern creek bridge and the Esplanade memorial benches. Two previously running areas supplied photo- and survey-screened stair fixes. Thirty-six mapped curb warnings received fitted dome meshes. Their pattern, dimensions and color use the Berkeley pilot convention. The full place reopened offline at 0.28 m/stud with 6,430 meshes, 232 material images and 2,754,182 triangles. The route audit had 37,059 paving hits across 37,133 samples, with 330 comparisons showing terrain above paving by more than 2 cm. Studio playback and the unresolved east Chemistry approach remain open.

V22 prioritizes building exteriors. Dwinelle's east frontage includes three photographed double-door banks, two flanking lower windows, 13 upper windows and the balcony. The packed reveals and underside passed 3,138 geometric samples across the two facade replays. Other scoped building changes add detail to Doe, Wheeler, Wellman, Evans, Bowles, the Hearst Mining Building and Physics North. The campus retains 66 tiles at 0.28 m/stud. The refreshed roof audit found an attributed non-proxy shell for 399 of 400 mapped building records, including the Campanile alias. This is broad shell coverage. It does not establish ground-photo accuracy for every building part. Independent survey controls still leave uncertainty at some entries and the separate International House dome.

## Integrate the Berkeley and San Francisco updates

**Goal.** Bring the local Berkeley refinements and San Francisco generator into GitHub `main` alongside the merged Seoul work.

**Requirements and acceptance checks.** Every existing branch tip should be reachable from `main`. The pull request should carry all pending project source, tests and documentation and pass the generator checks.

**Constraints and assumptions.** Generated Studio places, survey caches and tool logs stay local.

**Approach and data flow.** Snapshot the local source into a separate worktree, replay it on the latest `main` and open one pull request for the shared generator changes and both regional workflows.

**Implementation checklist.**

1. [x] Fetch and check branch ancestry and capture the pending source files.
2. [x] Reconcile the city and campus options in the shared runner and preserve both sets of mapped features.
3. [x] Run the repository tests, check both CLI entry points and verify the San Francisco district selection.
4. Verify the GitHub merge and confirm that the reviewed commit is on `main`.

**Decisions and tradeoffs.** Keep both the city landmark configuration and the Berkeley landmark replay in the shared runner. Preserve the verified native workflows and their original settings.

**Verification and limitations.** The San Francisco plan selected 390 distinct districts covering all 20 county land components. This integration does not regenerate the full set of Studio places.
