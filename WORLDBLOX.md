# Worldblox: what we built and what we can prove

*Berkeley pilot · December 4, 2026 · Includes the P516 campus review.*

We want to pick a rectangle anywhere in the world and walk through that place in Roblox. Berkeley is our first test. From above, getting the campus to look familiar was the easy part. You can recognize it from the shape of a few roads and buildings. Walk up to South Hall and you notice different things: whether the porch sticks out far enough, whether the windows sit inside the brick, and whether the stairs actually meet the path.

We have a generator that builds the whole campus grid at real scale. We also have a detailed South Hall exterior that we opened in Studio. Those are two different accomplishments. South Hall took registered photos, survey points, architectural references and a building-specific pass. The shared generator can recover some of that detail elsewhere. We haven’t reproduced South Hall quality on every building.

[Full campus build instructions](README.md) · [South Hall from four sides](build/south-hall-final/south-hall-four-sides.jpg) · [What Studio actually imported](research/berkeley/south-hall/README.md)

![The campus rectangle we chose in the chat. The saved build bounds are the reproducible boundary.](research/progress-images/figures/scope.png)

*The campus rectangle we chose in the chat. The saved build bounds are the reproducible boundary.*

[Arnis comparisons](#what-we-compared-against) · [South Hall, stairs and pathways](#what-changed-when-we-walked-through-it) · [Chronological photo gallery](#visual-record) · [All saved comparison views](#saved-baseline-comparisons)

## What happens when we give it a location?

1. **Set the scale once.** We project latitude and longitude into a local frame measured in meters. The Berkeley rectangle runs from −122.2670 to −122.2492 longitude and 37.8681 to 37.8754 latitude. That covers about 1,566 × 810 m in 11 columns and six rows. A full tile is 143.36 m wide, or 512 Roblox studs. Crossing a tile boundary should never move a building or introduce a step in a path. The exported ruler is 28 m long and should measure 100 studs in Studio. [Grid](worldblox/grid.py) · [Roblox units](https://create.roblox.com/docs/physics/units)
2. **Build the ground and lay out the map.** OpenStreetMap gives us footprints, building parts, paths, roads, water, stairs and whatever dimensions or materials contributors recorded. The global adapter samples elevation and land cover. Where we have surveyed ground, we can adjust the terrain vertices to observations while pinning shared borders. Paths follow the actual terrain triangles. A bridge deck or a stair flight needs its own geometry because a person can walk above the ground. [Map compiler](worldblox/mapdata.py) · [Global adapter](worldblox/global_survey.py) · [Terrain experiment](research/terrain-fit/README.md)
3. **Build each exterior.** The footprint determines where the walls go, including inner rings for courtyards. Heights come from the available measurements or map tags, with estimates where those are missing. In a survey-backed region we can screen vegetation, fit roof heights to nearby returns and use Roofer to generate candidate roof planes. We check the eaves, roof interior and foundation before accepting a replacement. An aerial image can supply roof color. It has little to say about the door under an overhang. [Building generator](worldblox/buildings.py) · [Roofer comparison](research/berkeley/roofer/campus-results.md)
4. **Add detail where we can locate it.** The ordinary generator can use mapped entrances, survey-supported wall projections and elevated walking surfaces. In separate image-assisted experiments, Grounding DINO finds candidate windows and doors, SAM 2 outlines candidates, and matched points across registered photos give us metric positions. We build frames, glass, stairs and porch members as geometry. Brick courses, roughness and shallow texture can live in materials. A detector box in one image tells us neither the depth of the window nor what the back wall looks like. [Facade observations and models](worldblox/data/facades/README.md) · [Photo and LiDAR experiments](research/transfer/walking-facades)
5. **Write the meshes and grade what came out.** Python does the generation. NumPy and SciPy handle numerical fitting, Shapely handles map geometry, and trimesh handles solids and GLB export. Native tools include Roofer and COLMAP. Blender gives us fixed walking views. Luau handles placement and checks in Studio. We reload the tile and assembled GLBs, check hashes, scale, topology and tile edges, then intersect the exported triangles with rays at real reference coordinates. A successful export proves the file loads. The comparison to independent observations tells us how close it is. [Compiler](worldblox/build.py) · [Export verifier](worldblox/verify.py) · [Studio scale check](scripts/studio_check.luau)

## Where the data comes from

| Source | What we used it for | Where its evidence runs out |
| --- | --- | --- |
| OpenStreetMap | Worldwide footprint and street layout, levels, entrances, step counts, roof and surface tags where present. We pin responses so two methods see the same map. | An untagged wall has no window layout. Neighboring outlines can disagree. [OSM](https://www.openstreetmap.org/copyright) · [Berkeley snapshot used for comparison](research/berkeley/arnis-run.md) |
| Copernicus DEM, ESA WorldCover, NOAA ETOPO | Worldwide surface elevation, broad land-cover classes and fallback relief. | Resampling a 30 m elevation product onto a finer mesh cannot recover a 20 cm curb. The global adapter has no direct roof observations. [Copernicus](https://registry.opendata.aws/copernicus-dem/) · [WorldCover](https://esa-worldcover.org/en/data-access) · [ETOPO](https://www.ncei.noaa.gov/products/etopo-global-relief-model) |
| Alameda County 2021 airborne LiDAR, Northern California 2018 flight, California NAIP 2022 imagery | Newer survey for Berkeley construction. Earlier flight for a separate height check. Four-band aerial imagery for roof appearance and vegetation screening. | Different dates, trees, renovations and weak vertical-wall coverage affect the comparison. Repeated experiments on the earlier flight make it a familiar benchmark. [2021 survey](https://www.fisheries.noaa.gov/inport/item/71712) · [2018 survey](https://www.fisheries.noaa.gov/inport/item/58957) · [NAIP](https://publish.data.ca.gov/dataset/naip-2022-4-band-60cm-california) |
| Wikimedia Commons, Wikidata, KartaView, Berkeley archival and accessibility records | Exterior views, building identity, porch and entrance controls, historical elevations. The KartaView inventory found 2,541 photos in 18 sequences. South Hall’s closest in-grid camera was 256 m away, so its useful photos came from other sources. | A camera near a building may face away from it. Capture date, photographer, license and visibility matter for each view. Mapillary and Panoramax were investigated separately. [Photo source audit](research/berkeley/source-assessment.md) · [Elevation observations](worldblox/data/facades/south-hall-elevations.json) |
| Berkeley campus GIS, city roofprints and tree inventory, historical models and scans | Independent checks on pavement vs. landscape, roof outlines, tree evidence and selected landmarks. | These are Berkeley references. Several historical assets have uncertain reuse terms. A survey polygon can establish that a spot is paved without identifying asphalt versus concrete. [Campus surface sources](research/berkeley/campus-surface-sources) · [City layers](research/berkeley/berkeley-city-layers.json) |
| Overture, GlobalBuildingAtlas, Dutch 3DBAG and AHN, Japanese PLATEAU and other regional sources | Tested footprint and height availability, imported surveyed solids, compared roof and terrain reconstructions across acquisitions, and tested facade rules outside Berkeley. | Some providers reuse OSM. A second copy of the same outline gives us no independent confirmation. Coverage and license differ by product. [Global source audit](research/transfer/global-source-audit) · [Atlas height trials](research/transfer/global-atlas-heights) · [Dutch transfer](research/transfer/rotterdam) · [Tokyo transfer](research/transfer/tokyo-openings) |
| ETH3D, eTRIMS and IFC examples | Controlled tests of camera registration, facade openings, repeated-window rules and importing supplied exterior geometry. | These test components. They do not supply detailed exteriors for arbitrary Berkeley buildings. [ETH3D trials](research/transfer/eth3d-openings) · [eTRIMS trials](research/transfer/etrims-windows) · [IFC exterior study](research/transfer/ifc-exterior) |

## What we compared against

| Comparator | What we actually ran | Result and scope |
| --- | --- | --- |
| Arnis-Roblox | Upstream compiler on the same OSM snapshot, bounding box and scale. Its balanced run produced 437 chunks and 384 building IDs. We also inspected max-detail and aerial variants. | Across 11 locked buildings, Arnis roofs covered 807 of 1,113 probes and Worldblox covered all 1,113. On the **same 807 hits**, median / 90th-percentile height errors were **3.71 / 10.72 m** for Arnis and **0.27 / 1.12 m** for Worldblox. Worldblox used richer survey inputs. This measures the two systems’ roof heights, not the effect of agents or a campus-wide realism score. [Upstream](https://github.com/adpena/arnis-roblox) · [Scoring procedure](research/berkeley/arnis-run.md) · [Other Arnis profiles](build/berkeley-arnis-all-options/RESULTS.md) |
| Handwritten, agent-proposed and random roof rules | Same rule vocabulary and mesh budget. Six proposals per round, three rounds, 18 agent proposals against 18 seeded random proposals. Selection on 17 western buildings, final evaluation on 11 eastern buildings. | On all 1,113 eastern probes, median / p90 was **0.280 / 1.848 m** handwritten, **0.271 / 1.806 m** agent, **0.284 / 1.920 m** random. Random won the separate building-weighted score. This is the comparison that isolates program search. The run records zero paid OpenRouter requests. [Frozen scores and policy](research/berkeley/results.json) · [Development trials](research/berkeley/development.json) |
| Native Roofer | Compared reduced 1 m inputs, real returns sampled per 30 cm cell, full-resolution raw crops, our existing shells, and hybrids that selectively fit or replace roofs. | On 273 roofs with enough common observations, mean per-building p90 was **1.559 m** for our existing shells, **7.325 m** for the reduced cloud, **1.232 m** with 30 cm sampling and **1.295 m** with full raw crops. Sampling, batching and ground representation all varied. Some roofs got worse even with the best overall input. [Native solver](https://github.com/3DBAG/roofer) · [Protocol and all roof variants](research/berkeley/roofer/campus-results.md) |
| City3D | Built the native solver and tried the 11-building set, then one smaller building. | Both reached reconstruction and timed out before producing a final mesh. We have runtime observations and no comparable accuracy score. [Native solver](https://github.com/tudelft3d/City3D) · [Run record](research/berkeley/city3d-run.md) |
| WorldCraft and Minecraft Arnis | WorldCraft inspired the idea that agents could improve one shared procedural program. Minecraft Arnis is related work on reconstructing places with a fixed block palette. | Our geometry comes from metric surfaces and solids. We have no scored WorldCraft output, verified account of its exact imagery, or side-by-side Minecraft score. [WorldCraft](https://www.worldcraft.gg/) · [Minecraft Arnis](https://github.com/louis-e/arnis) |

![Worldblox (left) and Arnis-Roblox (right) over the same Berkeley grid. The overhead view shows coverage and layout.](research/progress-images/figures/arnis-overhead.png)

*Worldblox (left) and Arnis-Roblox (right) over the same Berkeley grid. The overhead view shows coverage and layout.*

![The Campanile at a closer camera distance. The roof benchmark in the table measures height and coverage separately from appearance.](research/progress-images/figures/arnis-tower.png)

*The Campanile at a closer camera distance. The roof benchmark in the table measures height and coverage separately from appearance.*

<details>
<summary>More Arnis camera views, quality settings and aerial imagery</summary>

![A second view across campus using the two generators.](research/progress-images/figures/arnis-overview.png)

*A second view across campus using the two generators.*

![The South Hall area in the Arnis comparison. Our later specialist South Hall study is shown below.](research/progress-images/figures/arnis-south-hall.png)

*The South Hall area in the Arnis comparison. Our later specialist South Hall study is shown below.*

![Arnis quality-profile comparison on the Berkeley pilot.](research/progress-images/figures/arnis-profiles.png)

*Arnis quality-profile comparison on the Berkeley pilot.*

![Arnis with the aerial option. It is a separate baseline variant.](research/progress-images/figures/arnis-aerial.png)

*Arnis with the aerial option. It is a separate baseline variant.*

</details>

![Walking views from the roof-selection trial. The survey comparisons in the Roofer table quantify changes that can be hard to see from the ground.](research/progress-images/figures/roof.jpg)

*Walking views from the roof-selection trial. The survey comparisons in the Roofer table quantify changes that can be hard to see from the ground.*

For individual changes we also compare against the exact previous mesh: flat vs. fitted roofs, original vs. least-squares vs. robust ground fitting, mapped vs. inferred stair counts, full-frame vs. cropped window detection, and raw stereo fits vs. the windows finally attached to a wall. Each test answers a different question. A roof-height score can’t tell us whether we put the front door in the right place. [Full comparison ledger](research/TRIALS.md)

## What changed when we walked through it

**South Hall set the detail target.** We fitted three mansard roof sections to airborne measurements, registered two 2013 views of the east entrance, triangulated the porch and built the apertures, recessed panes, arches, balustrades and stairs. The Studio model has 58 MeshParts and 174,084 triangles. A separate 2018 photo checks the visible side. Ironwork dimensions, some south openings and the present west finish are estimates. This is our best example of how the geometry should read up close, and also our clearest example of how much evidence that takes. [Photos, model and fixed views](research/berkeley/south-hall/README.md)

![South Hall from a real camera, the earlier model, and the detailed reconstruction. Look at the depth of the porch and the window surrounds.](research/progress-images/figures/south-hall.jpg)

*South Hall from a real camera, the earlier model, and the detailed reconstruction. Look at the depth of the porch and the window surrounds.*

![Four sides of the specialist model. Some rear and end details still depend on architectural estimates.](research/progress-images/figures/south-hall-sides.jpg)

*Four sides of the specialist model. Some rear and end details still depend on architectural estimates.*

**The same ground-fitting rule worked outside Berkeley.** Each survey point tells us where the triangle under it should sit. We solve for the terrain vertex heights, give outliers less weight and keep the borders fixed. On the Berkeley ground benchmark, p90 error fell from 12.22 to 11.11 cm across 1,016,943 positions. On 284,157 Rotterdam positions, the same rule took it from 16.39 to 13.32 cm. Some Berkeley stairs and bridges got worse when terrain moved under them. That led to separate tests for path support and exposed risers. [Terrain protocol and results](research/terrain-fit/README.md) · [Stair trials](research/transfer/stair-surfaces)

**We could fix paths in batches.** In one full campus export, 150 path spans on 104 ways had enough ground evidence and clearance to lower the pavement safely in the model. On 23,300 probes from the older survey, mean height error fell from 26.7 to 15.7 cm. In another trial, a gap where three footways met a service road produced a nearly 20 cm drop. Filling 0.11 m² brought it down to 0.48 cm at the failing lane. The other 542 measured connections stayed the same at the recorded precision. [Path-span grade](build/campus-hearst-side-extent/path-span-grade.json) · [Junction readback](research/transfer/path-junctions/paving-corner-grade.json)

![Fixed walking views for the path-height experiment. The measured change was easier to see in the survey errors than in the renders.](research/progress-images/figures/paths.jpg)

*Fixed walking views for the path-height experiment. The measured change was easier to see in the survey errors than in the renders.*

![Stair approaches and enclosed terminal risers. Horizontal rays tested whether the model had an actual vertical face at the edge of the tread.](research/progress-images/figures/stairs.jpg)

*Stair approaches and enclosed terminal risers. Horizontal rays tested whether the model had an actual vertical face at the edge of the tread.*

![The northeast junction before and after filling the 0.11 m² paving gap. The failing lane went from a 19.75 cm drop to a 0.48 cm rise.](research/progress-images/figures/gap.jpg)

*The northeast junction before and after filling the 0.11 m² paving gap. The failing lane went from a 19.75 cm drop to a 0.48 cm rise.*

**One ugly “shadow” was two roads fighting for the same pixels.** The concrete footway and asphalt service road occupied the same plane. Raising the asphalt by 1 mm made the triangle pattern disappear in a controlled render. We then changed the generator to trim overlapping pavement at mapped junctions. The P508 replay improved 29 of 30 flagged footways with identical sampled coverage. P509 extended the rule to footways that join partway along a service road. P510 cleared the broad visible flicker at the sampled `w31146009` junction. P516 also cleared the sampled overlaps at Bauer Wurster and Donner Lab with unchanged coverage. [Junction measurements](research/transfer/path-junctions/service-overlap-grade.json) · [P516 results](research/berkeley/p516-review.json)

![The dark triangles disappear when we raise the asphalt 1 mm for diagnosis. The shared generator fixes ownership of the overlapping surface.](research/progress-images/figures/overlap.jpg)

*The dark triangles disappear when we raise the asphalt 1 mm for diagnosis. The shared generator fixes ownership of the overlapping surface.*

**At 2225 Hearst, we caught a failure a photo-only grader would have missed.** Two window rectangles reconstructed from 2018 street photos matched detections in a third view at 92% and 94% box overlap. When we attached the windows to the mapped wall, the actual exported placements scored 52% and 9% in that view. We checked the surrounding wall against LiDAR. None of 47 perimeter returns supported the proposed historic depths within 12 cm. We kept those windows out of the shared generator. Oblique camera angles make even a small error in wall depth matter. [Survey counts](research/transfer/walking-facades/hearst-opening-wall-support.json) · [Trials P497–502](research/TRIALS.md)

![Historic Hearst Avenue detections projected into the camera views. This tests the photo fit.](research/progress-images/figures/hearst-photos.jpg)

*Historic Hearst Avenue detections projected into the camera views. This tests the photo fit.*

![The two openings attached to the trial wall. Their final placements scored 52% and 9% overlap in the third view, so this version stayed out of the shared generator.](research/progress-images/figures/hearst-mesh.jpg)

*The two openings attached to the trial wall. Their final placements scored 52% and 9% overlap in the third view, so this version stayed out of the shared generator.*

## What the agents do, and where we stopped

Our main bet is that fixing a shared rule saves us from repairing the same mistake on every street. The roof experiment is an example we actually ran: agents propose small programs, numerical graders reopen the resulting geometry, and selection uses a separate part of campus. For regional review we also tested grouping pieces belonging to one physical building and prioritizing features with weak or conflicting measurements. A roof queue selected 45 of 179 eastern features and included 11 of 13 known large discrepancies. That measures queue selection. We haven’t measured production agent calls saved. [Roof experiment](research/berkeley/results.json) · [Routing results](research/berkeley/refinement-routing/results.json) · [Physical building groups](research/review-groups/README.md)

The campus-wide agent correction pass remains open. The P508 replay measured whether one shared rule improves previously uninspected junctions. The global generator and the survey-backed Berkeley builds use different inputs and settings. [Regional strategy](research/region-to-roblox.md) · [Experiment plan](PLAN.md)

## P516 campus review

The combined campus preserves detailed South Hall and adds the Campanile, Wheeler Hall's south facade, and finer grass texture. Matched software views show the exported GLBs at the same camera positions. The 66-tile package passed the export checks. P509 is the latest campus checked through Studio's standard importer. The next demo route runs from Sproul Plaza through Sather Gate after the gate and surveyed bridge are restored. [Handoff](HANDOFF.md) · [P516 measurements](research/berkeley/p516-review.json)

![The Campanile before and after the P516 reconstruction.](research/progress-images/figures/p516-campanile.jpg)

[Wheeler Hall](research/progress-images/figures/p516-wheeler.jpg) · [Memorial Glade](research/progress-images/figures/p516-memorial-glade.jpg) · [Donner Lab](research/progress-images/figures/p516-donner.jpg)

## Visual record

The chat gallery follows the order we first saw each image. It includes the initial map, Studio inspections, real photographs, camera registration, geometry trials, and rejected versions. Open a group for thumbnails, then select an image number for the full-size copy. Numbers follow the recovered image sequence. The two omitted frames are a private planning conversation and a QR-code screen. Repeated copies with identical image bytes appear once. Capture dates for the real scenes can be much earlier than the chat dates shown here.

<details>
<summary>001–026 · Nov 30 13:26 to Nov 30 17:18</summary>

![Thumbnail index 001–026](research/progress-images/plates/chat-001.jpg)

Full size: [001](research/progress-images/chat/001.jpg) · [003](research/progress-images/chat/003.png) · [004](research/progress-images/chat/004.png) · [006](research/progress-images/chat/006.png) · [007](research/progress-images/chat/007.png) · [008](research/progress-images/chat/008.jpg) · [009](research/progress-images/chat/009.jpg) · [010](research/progress-images/chat/010.jpg) · [011](research/progress-images/chat/011.jpg) · [012](research/progress-images/chat/012.jpg) · [013](research/progress-images/chat/013.jpg) · [014](research/progress-images/chat/014.jpg) · [015](research/progress-images/chat/015.jpg) · [016](research/progress-images/chat/016.jpg) · [017](research/progress-images/chat/017.jpg) · [018](research/progress-images/chat/018.jpg) · [019](research/progress-images/chat/019.jpg) · [020](research/progress-images/chat/020.jpg) · [021](research/progress-images/chat/021.jpg) · [022](research/progress-images/chat/022.jpg) · [023](research/progress-images/chat/023.jpg) · [024](research/progress-images/chat/024.jpg) · [025](research/progress-images/chat/025.jpg) · [026](research/progress-images/chat/026.jpg)

</details>

<details>
<summary>027–050 · Nov 30 17:20 to Nov 30 21:23</summary>

![Thumbnail index 027–050](research/progress-images/plates/chat-002.jpg)

Full size: [027](research/progress-images/chat/027.jpg) · [028](research/progress-images/chat/028.jpg) · [029](research/progress-images/chat/029.jpg) · [030](research/progress-images/chat/030.png) · [031](research/progress-images/chat/031.jpg) · [032](research/progress-images/chat/032.png) · [033](research/progress-images/chat/033.png) · [034](research/progress-images/chat/034.jpg) · [035](research/progress-images/chat/035.jpg) · [036](research/progress-images/chat/036.png) · [037](research/progress-images/chat/037.png) · [038](research/progress-images/chat/038.jpg) · [039](research/progress-images/chat/039.jpg) · [040](research/progress-images/chat/040.jpg) · [041](research/progress-images/chat/041.jpg) · [042](research/progress-images/chat/042.jpg) · [043](research/progress-images/chat/043.jpg) · [044](research/progress-images/chat/044.jpg) · [045](research/progress-images/chat/045.jpg) · [046](research/progress-images/chat/046.jpg) · [047](research/progress-images/chat/047.jpg) · [048](research/progress-images/chat/048.jpg) · [049](research/progress-images/chat/049.png) · [050](research/progress-images/chat/050.png)

</details>

<details>
<summary>051–074 · Nov 30 21:26 to Dec 01 04:31</summary>

![Thumbnail index 051–074](research/progress-images/plates/chat-003.jpg)

Full size: [051](research/progress-images/chat/051.png) · [052](research/progress-images/chat/052.jpg) · [053](research/progress-images/chat/053.jpg) · [054](research/progress-images/chat/054.jpg) · [055](research/progress-images/chat/055.jpg) · [056](research/progress-images/chat/056.jpg) · [057](research/progress-images/chat/057.jpg) · [058](research/progress-images/chat/058.jpg) · [059](research/progress-images/chat/059.jpg) · [060](research/progress-images/chat/060.jpg) · [061](research/progress-images/chat/061.jpg) · [062](research/progress-images/chat/062.jpg) · [063](research/progress-images/chat/063.jpg) · [064](research/progress-images/chat/064.jpg) · [065](research/progress-images/chat/065.jpg) · [066](research/progress-images/chat/066.jpg) · [067](research/progress-images/chat/067.jpg) · [068](research/progress-images/chat/068.jpg) · [069](research/progress-images/chat/069.jpg) · [070](research/progress-images/chat/070.png) · [071](research/progress-images/chat/071.png) · [072](research/progress-images/chat/072.png) · [073](research/progress-images/chat/073.png) · [074](research/progress-images/chat/074.png)

</details>

<details>
<summary>075–098 · Dec 01 09:51 to Dec 01 11:15</summary>

![Thumbnail index 075–098](research/progress-images/plates/chat-004.jpg)

Full size: [075](research/progress-images/chat/075.png) · [076](research/progress-images/chat/076.png) · [077](research/progress-images/chat/077.jpg) · [078](research/progress-images/chat/078.jpg) · [079](research/progress-images/chat/079.jpg) · [080](research/progress-images/chat/080.jpg) · [081](research/progress-images/chat/081.jpg) · [082](research/progress-images/chat/082.jpg) · [083](research/progress-images/chat/083.jpg) · [084](research/progress-images/chat/084.jpg) · [085](research/progress-images/chat/085.jpg) · [086](research/progress-images/chat/086.jpg) · [087](research/progress-images/chat/087.jpg) · [088](research/progress-images/chat/088.jpg) · [089](research/progress-images/chat/089.jpg) · [090](research/progress-images/chat/090.jpg) · [091](research/progress-images/chat/091.jpg) · [092](research/progress-images/chat/092.jpg) · [093](research/progress-images/chat/093.jpg) · [094](research/progress-images/chat/094.jpg) · [095](research/progress-images/chat/095.jpg) · [096](research/progress-images/chat/096.jpg) · [097](research/progress-images/chat/097.jpg) · [098](research/progress-images/chat/098.jpg)

</details>

<details>
<summary>099–122 · Dec 01 11:17 to Dec 01 12:03</summary>

![Thumbnail index 099–122](research/progress-images/plates/chat-005.jpg)

Full size: [099](research/progress-images/chat/099.jpg) · [100](research/progress-images/chat/100.jpg) · [101](research/progress-images/chat/101.jpg) · [102](research/progress-images/chat/102.jpg) · [103](research/progress-images/chat/103.jpg) · [104](research/progress-images/chat/104.jpg) · [105](research/progress-images/chat/105.jpg) · [106](research/progress-images/chat/106.jpg) · [107](research/progress-images/chat/107.jpg) · [108](research/progress-images/chat/108.jpg) · [109](research/progress-images/chat/109.jpg) · [110](research/progress-images/chat/110.jpg) · [111](research/progress-images/chat/111.jpg) · [112](research/progress-images/chat/112.jpg) · [113](research/progress-images/chat/113.jpg) · [114](research/progress-images/chat/114.jpg) · [115](research/progress-images/chat/115.jpg) · [116](research/progress-images/chat/116.jpg) · [117](research/progress-images/chat/117.jpg) · [118](research/progress-images/chat/118.jpg) · [119](research/progress-images/chat/119.jpg) · [120](research/progress-images/chat/120.jpg) · [121](research/progress-images/chat/121.jpg) · [122](research/progress-images/chat/122.jpg)

</details>

<details>
<summary>123–146 · Dec 01 12:06 to Dec 01 13:34</summary>

![Thumbnail index 123–146](research/progress-images/plates/chat-006.jpg)

Full size: [123](research/progress-images/chat/123.jpg) · [124](research/progress-images/chat/124.jpg) · [125](research/progress-images/chat/125.jpg) · [126](research/progress-images/chat/126.jpg) · [127](research/progress-images/chat/127.jpg) · [128](research/progress-images/chat/128.jpg) · [129](research/progress-images/chat/129.jpg) · [130](research/progress-images/chat/130.jpg) · [131](research/progress-images/chat/131.jpg) · [132](research/progress-images/chat/132.jpg) · [133](research/progress-images/chat/133.jpg) · [134](research/progress-images/chat/134.jpg) · [135](research/progress-images/chat/135.jpg) · [136](research/progress-images/chat/136.jpg) · [137](research/progress-images/chat/137.jpg) · [138](research/progress-images/chat/138.jpg) · [139](research/progress-images/chat/139.jpg) · [140](research/progress-images/chat/140.jpg) · [141](research/progress-images/chat/141.jpg) · [142](research/progress-images/chat/142.jpg) · [143](research/progress-images/chat/143.jpg) · [144](research/progress-images/chat/144.jpg) · [145](research/progress-images/chat/145.png) · [146](research/progress-images/chat/146.jpg)

</details>

<details>
<summary>147–170 · Dec 01 13:39 to Dec 01 14:58</summary>

![Thumbnail index 147–170](research/progress-images/plates/chat-007.jpg)

Full size: [147](research/progress-images/chat/147.png) · [148](research/progress-images/chat/148.jpg) · [149](research/progress-images/chat/149.png) · [150](research/progress-images/chat/150.jpg) · [151](research/progress-images/chat/151.jpg) · [152](research/progress-images/chat/152.jpg) · [153](research/progress-images/chat/153.jpg) · [154](research/progress-images/chat/154.jpg) · [155](research/progress-images/chat/155.jpg) · [156](research/progress-images/chat/156.jpg) · [157](research/progress-images/chat/157.jpg) · [158](research/progress-images/chat/158.jpg) · [159](research/progress-images/chat/159.jpg) · [160](research/progress-images/chat/160.jpg) · [161](research/progress-images/chat/161.jpg) · [162](research/progress-images/chat/162.jpg) · [163](research/progress-images/chat/163.jpg) · [164](research/progress-images/chat/164.jpg) · [165](research/progress-images/chat/165.jpg) · [166](research/progress-images/chat/166.jpg) · [167](research/progress-images/chat/167.jpg) · [168](research/progress-images/chat/168.jpg) · [169](research/progress-images/chat/169.jpg) · [170](research/progress-images/chat/170.jpg)

</details>

<details>
<summary>171–194 · Dec 01 14:59 to Dec 01 15:56</summary>

![Thumbnail index 171–194](research/progress-images/plates/chat-008.jpg)

Full size: [171](research/progress-images/chat/171.jpg) · [172](research/progress-images/chat/172.jpg) · [173](research/progress-images/chat/173.jpg) · [174](research/progress-images/chat/174.jpg) · [175](research/progress-images/chat/175.jpg) · [176](research/progress-images/chat/176.jpg) · [177](research/progress-images/chat/177.jpg) · [178](research/progress-images/chat/178.jpg) · [179](research/progress-images/chat/179.jpg) · [180](research/progress-images/chat/180.jpg) · [181](research/progress-images/chat/181.jpg) · [182](research/progress-images/chat/182.jpg) · [183](research/progress-images/chat/183.jpg) · [184](research/progress-images/chat/184.jpg) · [185](research/progress-images/chat/185.jpg) · [186](research/progress-images/chat/186.jpg) · [187](research/progress-images/chat/187.png) · [188](research/progress-images/chat/188.png) · [189](research/progress-images/chat/189.jpg) · [190](research/progress-images/chat/190.jpg) · [191](research/progress-images/chat/191.jpg) · [192](research/progress-images/chat/192.jpg) · [193](research/progress-images/chat/193.jpg) · [194](research/progress-images/chat/194.jpg)

</details>

<details>
<summary>195–218 · Dec 01 16:00 to Dec 01 17:03</summary>

![Thumbnail index 195–218](research/progress-images/plates/chat-009.jpg)

Full size: [195](research/progress-images/chat/195.jpg) · [196](research/progress-images/chat/196.jpg) · [197](research/progress-images/chat/197.jpg) · [198](research/progress-images/chat/198.jpg) · [199](research/progress-images/chat/199.jpg) · [200](research/progress-images/chat/200.jpg) · [201](research/progress-images/chat/201.jpg) · [202](research/progress-images/chat/202.jpg) · [203](research/progress-images/chat/203.jpg) · [204](research/progress-images/chat/204.jpg) · [205](research/progress-images/chat/205.jpg) · [206](research/progress-images/chat/206.jpg) · [207](research/progress-images/chat/207.jpg) · [208](research/progress-images/chat/208.jpg) · [209](research/progress-images/chat/209.jpg) · [210](research/progress-images/chat/210.jpg) · [211](research/progress-images/chat/211.jpg) · [212](research/progress-images/chat/212.jpg) · [213](research/progress-images/chat/213.png) · [214](research/progress-images/chat/214.png) · [215](research/progress-images/chat/215.jpg) · [216](research/progress-images/chat/216.jpg) · [217](research/progress-images/chat/217.jpg) · [218](research/progress-images/chat/218.png)

</details>

<details>
<summary>219–242 · Dec 01 17:04 to Dec 01 17:37</summary>

![Thumbnail index 219–242](research/progress-images/plates/chat-010.jpg)

Full size: [219](research/progress-images/chat/219.png) · [220](research/progress-images/chat/220.png) · [221](research/progress-images/chat/221.jpg) · [222](research/progress-images/chat/222.jpg) · [223](research/progress-images/chat/223.png) · [224](research/progress-images/chat/224.png) · [225](research/progress-images/chat/225.jpg) · [226](research/progress-images/chat/226.png) · [227](research/progress-images/chat/227.png) · [228](research/progress-images/chat/228.png) · [229](research/progress-images/chat/229.jpg) · [230](research/progress-images/chat/230.jpg) · [231](research/progress-images/chat/231.jpg) · [232](research/progress-images/chat/232.jpg) · [233](research/progress-images/chat/233.jpg) · [234](research/progress-images/chat/234.png) · [235](research/progress-images/chat/235.jpg) · [236](research/progress-images/chat/236.jpg) · [237](research/progress-images/chat/237.jpg) · [238](research/progress-images/chat/238.jpg) · [239](research/progress-images/chat/239.png) · [240](research/progress-images/chat/240.jpg) · [241](research/progress-images/chat/241.jpg) · [242](research/progress-images/chat/242.jpg)

</details>

<details>
<summary>243–266 · Dec 01 17:37 to Dec 01 18:34</summary>

![Thumbnail index 243–266](research/progress-images/plates/chat-011.jpg)

Full size: [243](research/progress-images/chat/243.jpg) · [244](research/progress-images/chat/244.jpg) · [245](research/progress-images/chat/245.jpg) · [246](research/progress-images/chat/246.jpg) · [247](research/progress-images/chat/247.jpg) · [248](research/progress-images/chat/248.jpg) · [249](research/progress-images/chat/249.jpg) · [250](research/progress-images/chat/250.jpg) · [251](research/progress-images/chat/251.jpg) · [252](research/progress-images/chat/252.jpg) · [253](research/progress-images/chat/253.jpg) · [254](research/progress-images/chat/254.jpg) · [255](research/progress-images/chat/255.jpg) · [256](research/progress-images/chat/256.jpg) · [257](research/progress-images/chat/257.jpg) · [258](research/progress-images/chat/258.png) · [259](research/progress-images/chat/259.png) · [260](research/progress-images/chat/260.png) · [261](research/progress-images/chat/261.png) · [262](research/progress-images/chat/262.png) · [263](research/progress-images/chat/263.png) · [264](research/progress-images/chat/264.jpg) · [265](research/progress-images/chat/265.jpg) · [266](research/progress-images/chat/266.jpg)

</details>

<details>
<summary>267–290 · Dec 01 18:35 to Dec 01 19:38</summary>

![Thumbnail index 267–290](research/progress-images/plates/chat-012.jpg)

Full size: [267](research/progress-images/chat/267.png) · [268](research/progress-images/chat/268.jpg) · [269](research/progress-images/chat/269.jpg) · [270](research/progress-images/chat/270.jpg) · [271](research/progress-images/chat/271.png) · [272](research/progress-images/chat/272.jpg) · [273](research/progress-images/chat/273.jpg) · [274](research/progress-images/chat/274.png) · [275](research/progress-images/chat/275.png) · [276](research/progress-images/chat/276.jpg) · [277](research/progress-images/chat/277.png) · [278](research/progress-images/chat/278.jpg) · [279](research/progress-images/chat/279.jpg) · [280](research/progress-images/chat/280.jpg) · [281](research/progress-images/chat/281.jpg) · [282](research/progress-images/chat/282.jpg) · [283](research/progress-images/chat/283.jpg) · [284](research/progress-images/chat/284.jpg) · [285](research/progress-images/chat/285.jpg) · [286](research/progress-images/chat/286.png) · [287](research/progress-images/chat/287.png) · [288](research/progress-images/chat/288.png) · [289](research/progress-images/chat/289.jpg) · [290](research/progress-images/chat/290.jpg)

</details>

<details>
<summary>291–314 · Dec 01 19:39 to Dec 01 19:54</summary>

![Thumbnail index 291–314](research/progress-images/plates/chat-013.jpg)

Full size: [291](research/progress-images/chat/291.jpg) · [292](research/progress-images/chat/292.jpg) · [293](research/progress-images/chat/293.jpg) · [294](research/progress-images/chat/294.jpg) · [295](research/progress-images/chat/295.jpg) · [296](research/progress-images/chat/296.jpg) · [297](research/progress-images/chat/297.jpg) · [298](research/progress-images/chat/298.jpg) · [299](research/progress-images/chat/299.jpg) · [300](research/progress-images/chat/300.jpg) · [301](research/progress-images/chat/301.jpg) · [302](research/progress-images/chat/302.jpg) · [303](research/progress-images/chat/303.jpg) · [304](research/progress-images/chat/304.jpg) · [305](research/progress-images/chat/305.jpg) · [306](research/progress-images/chat/306.jpg) · [307](research/progress-images/chat/307.jpg) · [308](research/progress-images/chat/308.jpg) · [309](research/progress-images/chat/309.jpg) · [310](research/progress-images/chat/310.jpg) · [311](research/progress-images/chat/311.jpg) · [312](research/progress-images/chat/312.jpg) · [313](research/progress-images/chat/313.jpg) · [314](research/progress-images/chat/314.jpg)

</details>

<details>
<summary>315–338 · Dec 01 19:55 to Dec 01 20:33</summary>

![Thumbnail index 315–338](research/progress-images/plates/chat-014.jpg)

Full size: [315](research/progress-images/chat/315.jpg) · [316](research/progress-images/chat/316.jpg) · [317](research/progress-images/chat/317.png) · [318](research/progress-images/chat/318.png) · [319](research/progress-images/chat/319.jpg) · [320](research/progress-images/chat/320.jpg) · [321](research/progress-images/chat/321.jpg) · [322](research/progress-images/chat/322.jpg) · [323](research/progress-images/chat/323.jpg) · [324](research/progress-images/chat/324.jpg) · [325](research/progress-images/chat/325.jpg) · [326](research/progress-images/chat/326.png) · [327](research/progress-images/chat/327.jpg) · [328](research/progress-images/chat/328.jpg) · [329](research/progress-images/chat/329.jpg) · [330](research/progress-images/chat/330.png) · [331](research/progress-images/chat/331.jpg) · [332](research/progress-images/chat/332.jpg) · [333](research/progress-images/chat/333.jpg) · [334](research/progress-images/chat/334.jpg) · [335](research/progress-images/chat/335.jpg) · [336](research/progress-images/chat/336.jpg) · [337](research/progress-images/chat/337.png) · [338](research/progress-images/chat/338.jpg)

</details>

<details>
<summary>339–362 · Dec 01 20:36 to Dec 02 03:33</summary>

![Thumbnail index 339–362](research/progress-images/plates/chat-015.jpg)

Full size: [339](research/progress-images/chat/339.jpg) · [340](research/progress-images/chat/340.jpg) · [341](research/progress-images/chat/341.jpg) · [342](research/progress-images/chat/342.jpg) · [343](research/progress-images/chat/343.jpg) · [344](research/progress-images/chat/344.jpg) · [345](research/progress-images/chat/345.jpg) · [346](research/progress-images/chat/346.jpg) · [347](research/progress-images/chat/347.png) · [348](research/progress-images/chat/348.jpg) · [349](research/progress-images/chat/349.jpg) · [350](research/progress-images/chat/350.jpg) · [351](research/progress-images/chat/351.jpg) · [352](research/progress-images/chat/352.jpg) · [353](research/progress-images/chat/353.jpg) · [354](research/progress-images/chat/354.jpg) · [355](research/progress-images/chat/355.jpg) · [356](research/progress-images/chat/356.jpg) · [357](research/progress-images/chat/357.jpg) · [358](research/progress-images/chat/358.jpg) · [359](research/progress-images/chat/359.jpg) · [360](research/progress-images/chat/360.png) · [361](research/progress-images/chat/361.jpg) · [362](research/progress-images/chat/362.jpg)

</details>

<details>
<summary>363–386 · Dec 02 03:36 to Dec 02 05:21</summary>

![Thumbnail index 363–386](research/progress-images/plates/chat-016.jpg)

Full size: [363](research/progress-images/chat/363.jpg) · [364](research/progress-images/chat/364.jpg) · [365](research/progress-images/chat/365.png) · [366](research/progress-images/chat/366.jpg) · [367](research/progress-images/chat/367.jpg) · [368](research/progress-images/chat/368.jpg) · [369](research/progress-images/chat/369.jpg) · [370](research/progress-images/chat/370.jpg) · [371](research/progress-images/chat/371.jpg) · [372](research/progress-images/chat/372.jpg) · [373](research/progress-images/chat/373.jpg) · [374](research/progress-images/chat/374.jpg) · [375](research/progress-images/chat/375.jpg) · [376](research/progress-images/chat/376.jpg) · [377](research/progress-images/chat/377.jpg) · [378](research/progress-images/chat/378.jpg) · [379](research/progress-images/chat/379.jpg) · [380](research/progress-images/chat/380.jpg) · [381](research/progress-images/chat/381.jpg) · [382](research/progress-images/chat/382.jpg) · [383](research/progress-images/chat/383.jpg) · [384](research/progress-images/chat/384.jpg) · [385](research/progress-images/chat/385.jpg) · [386](research/progress-images/chat/386.jpg)

</details>

<details>
<summary>387–410 · Dec 02 05:22 to Dec 02 06:56</summary>

![Thumbnail index 387–410](research/progress-images/plates/chat-017.jpg)

Full size: [387](research/progress-images/chat/387.jpg) · [388](research/progress-images/chat/388.jpg) · [389](research/progress-images/chat/389.jpg) · [390](research/progress-images/chat/390.jpg) · [391](research/progress-images/chat/391.jpg) · [392](research/progress-images/chat/392.jpg) · [393](research/progress-images/chat/393.jpg) · [394](research/progress-images/chat/394.jpg) · [395](research/progress-images/chat/395.png) · [396](research/progress-images/chat/396.jpg) · [397](research/progress-images/chat/397.jpg) · [398](research/progress-images/chat/398.jpg) · [399](research/progress-images/chat/399.jpg) · [400](research/progress-images/chat/400.jpg) · [401](research/progress-images/chat/401.jpg) · [402](research/progress-images/chat/402.jpg) · [403](research/progress-images/chat/403.jpg) · [404](research/progress-images/chat/404.png) · [405](research/progress-images/chat/405.png) · [406](research/progress-images/chat/406.png) · [407](research/progress-images/chat/407.png) · [408](research/progress-images/chat/408.jpg) · [409](research/progress-images/chat/409.jpg) · [410](research/progress-images/chat/410.jpg)

</details>

<details>
<summary>411–434 · Dec 02 07:04 to Dec 02 08:12</summary>

![Thumbnail index 411–434](research/progress-images/plates/chat-018.jpg)

Full size: [411](research/progress-images/chat/411.jpg) · [412](research/progress-images/chat/412.jpg) · [413](research/progress-images/chat/413.jpg) · [414](research/progress-images/chat/414.jpg) · [415](research/progress-images/chat/415.jpg) · [416](research/progress-images/chat/416.png) · [417](research/progress-images/chat/417.jpg) · [418](research/progress-images/chat/418.jpg) · [419](research/progress-images/chat/419.jpg) · [420](research/progress-images/chat/420.jpg) · [421](research/progress-images/chat/421.jpg) · [422](research/progress-images/chat/422.jpg) · [423](research/progress-images/chat/423.jpg) · [424](research/progress-images/chat/424.jpg) · [425](research/progress-images/chat/425.png) · [426](research/progress-images/chat/426.jpg) · [427](research/progress-images/chat/427.jpg) · [428](research/progress-images/chat/428.png) · [429](research/progress-images/chat/429.jpg) · [430](research/progress-images/chat/430.png) · [431](research/progress-images/chat/431.jpg) · [432](research/progress-images/chat/432.jpg) · [433](research/progress-images/chat/433.png) · [434](research/progress-images/chat/434.png)

</details>

<details>
<summary>435–458 · Dec 02 08:14 to Dec 02 09:00</summary>

![Thumbnail index 435–458](research/progress-images/plates/chat-019.jpg)

Full size: [435](research/progress-images/chat/435.png) · [436](research/progress-images/chat/436.jpg) · [437](research/progress-images/chat/437.jpg) · [438](research/progress-images/chat/438.jpg) · [439](research/progress-images/chat/439.jpg) · [440](research/progress-images/chat/440.png) · [441](research/progress-images/chat/441.png) · [442](research/progress-images/chat/442.jpg) · [443](research/progress-images/chat/443.png) · [444](research/progress-images/chat/444.jpg) · [445](research/progress-images/chat/445.jpg) · [446](research/progress-images/chat/446.png) · [447](research/progress-images/chat/447.jpg) · [448](research/progress-images/chat/448.png) · [449](research/progress-images/chat/449.png) · [450](research/progress-images/chat/450.png) · [451](research/progress-images/chat/451.png) · [452](research/progress-images/chat/452.png) · [453](research/progress-images/chat/453.png) · [454](research/progress-images/chat/454.png) · [455](research/progress-images/chat/455.png) · [456](research/progress-images/chat/456.jpg) · [457](research/progress-images/chat/457.png) · [458](research/progress-images/chat/458.png)

</details>

<details>
<summary>459–482 · Dec 02 09:04 to Dec 02 09:29</summary>

![Thumbnail index 459–482](research/progress-images/plates/chat-020.jpg)

Full size: [459](research/progress-images/chat/459.jpg) · [460](research/progress-images/chat/460.jpg) · [461](research/progress-images/chat/461.jpg) · [462](research/progress-images/chat/462.jpg) · [463](research/progress-images/chat/463.jpg) · [464](research/progress-images/chat/464.jpg) · [465](research/progress-images/chat/465.jpg) · [466](research/progress-images/chat/466.jpg) · [467](research/progress-images/chat/467.jpg) · [468](research/progress-images/chat/468.jpg) · [469](research/progress-images/chat/469.jpg) · [470](research/progress-images/chat/470.jpg) · [471](research/progress-images/chat/471.jpg) · [472](research/progress-images/chat/472.jpg) · [473](research/progress-images/chat/473.jpg) · [474](research/progress-images/chat/474.jpg) · [475](research/progress-images/chat/475.png) · [476](research/progress-images/chat/476.jpg) · [477](research/progress-images/chat/477.jpg) · [478](research/progress-images/chat/478.jpg) · [479](research/progress-images/chat/479.jpg) · [480](research/progress-images/chat/480.jpg) · [481](research/progress-images/chat/481.jpg) · [482](research/progress-images/chat/482.jpg)

</details>

<details>
<summary>483–488 · Dec 02 09:30 to Dec 02 09:53</summary>

![Thumbnail index 483–488](research/progress-images/plates/chat-021.jpg)

Full size: [483](research/progress-images/chat/483.jpg) · [484](research/progress-images/chat/484.jpg) · [485](research/progress-images/chat/485.jpg) · [486](research/progress-images/chat/486.jpg) · [487](research/progress-images/chat/487.png) · [488](research/progress-images/chat/488.png)

</details>


### Saved baseline comparisons

These additional project records collect the named comparison plates and matched before/after image pairs saved during experiments, including runs that never had an image displayed in chat. Pairs read left to right. Each entry names its experiment folder and opens an image copy kept with this report. PNG render copies are stored as full-resolution JPEGs here. The build folders retain the original files. A comparison can show a regression, an inconclusive result, or a change too small to see at that camera distance.

<details>
<summary>B001–B024 · saved experiment views</summary>

![Thumbnail index B001–B024](research/progress-images/plates/compare-001.jpg)

- B001 · area-review/south-hall- · [before](research/progress-images/baselines/bbd20aff9601da10b53a.jpg) / [after](research/progress-images/baselines/eb35ad4c59e1abd6319c.jpg)
- B002 · area-review/south-hall-roof-clay-comparison.jpg · [comparison](research/progress-images/baselines/3d04abed8cb925e44310.jpg)
- B003 · barbican-compiled-deck-final/0- · [before](research/progress-images/baselines/7f63ffb8ad35e0d61bd1.jpg) / [after](research/progress-images/baselines/4ae58bccde813658e347.jpg)
- B004 · barbican-compiled-deck-final/1- · [before](research/progress-images/baselines/55463f6889e90768b008.jpg) / [after](research/progress-images/baselines/908c813fb6c316ec9e8b.jpg)
- B005 · barbican-compiled-walking-decks/0- · [before](research/progress-images/baselines/6ab03d1c60d599b1647e.jpg) / [after](research/progress-images/baselines/ce045875e292fc72e467.jpg)
- B006 · barbican-compiled-walking-decks/1- · [before](research/progress-images/baselines/54bea395873859aeaf3b.jpg) / [after](research/progress-images/baselines/6dcbc9d5cfbec2f664d2.jpg)
- B007 · barbican-compiled-walking-decks/comparison.jpg · [comparison](research/progress-images/baselines/80446ed389bbd564a66d.jpg)
- B008 · barbican-deck-local-relief/0- · [before](research/progress-images/baselines/206ecdd6a262e46f7074.jpg) / [after](research/progress-images/baselines/1e1b3ee1f18ffba2fd66.jpg)
- B009 · barbican-deck-local-relief/1- · [before](research/progress-images/baselines/2d49a56dcc32c43019c3.jpg) / [after](research/progress-images/baselines/fe28da53679b23c51a27.jpg)
- B010 · barbican-deck-local-relief/comparison.jpg · [comparison](research/progress-images/baselines/3df27353d3901504616c.jpg)
- B011 · berkeley-anchored-facades/inferred/0- · [before](research/progress-images/baselines/9f204f6216be5f3da6d9.jpg) / [after](research/progress-images/baselines/dc4f9f27658e85cc5050.jpg)
- B012 · berkeley-anchored-facades/inferred/comparison.jpg · [comparison](research/progress-images/baselines/4bbae1a8d0775bb83474.jpg)
- B013 · berkeley-arnis/compare-campanile.png · [comparison](research/progress-images/baselines/a5b12a9557f466f78c1b.jpg)
- B014 · berkeley-arnis/compare-overhead.png · [comparison](research/progress-images/baselines/4561b52fc4677785fa58.jpg)
- B015 · berkeley-arnis/compare-overview.png · [comparison](research/progress-images/baselines/f0312c0b589acb76cb2b.jpg)
- B016 · berkeley-arnis/compare-south-hall.png · [comparison](research/progress-images/baselines/10018a4e81af54576c01.jpg)
- B017 · berkeley-arnis-all-options/compare-aerial.png · [comparison](research/progress-images/baselines/b42cfabd2d2eb6c83a50.jpg)
- B018 · berkeley-arnis-max/compare-profiles.png · [comparison](research/progress-images/baselines/7d4b6b025edb31245d40.jpg)
- B019 · berkeley-belfry-setback-arches/0- · [before](research/progress-images/baselines/2b845f355da920e45e66.jpg) / [after](research/progress-images/baselines/ef694c5ef7c3a94f552f.jpg)
- B020 · berkeley-belfry-width/0- · [before](research/progress-images/baselines/1b30ad9c57233e09f457.jpg) / [after](research/progress-images/baselines/a6d4114f0b9a602a2d89.jpg)
- B021 · berkeley-bike-stands/0- · [before](research/progress-images/baselines/7cf8732cbde2d35931e0.jpg) / [after](research/progress-images/baselines/8ab937ffb2e2471c0a9b.jpg)
- B022 · berkeley-bike-stands/comparison.jpg · [comparison](research/progress-images/baselines/ee9ce112304f9f1eef98.jpg)
- B023 · berkeley-campus-auto-decks-v2/0- · [before](research/progress-images/baselines/da2e30c04344b0e3f1a5.jpg) / [after](research/progress-images/baselines/22125cc2b406a2d014ec.jpg)
- B024 · berkeley-campus-auto-decks-v2/1- · [before](research/progress-images/baselines/ed477c0b926d5cf32276.jpg) / [after](research/progress-images/baselines/c1fe4aab1937826f0835.jpg)

</details>

<details>
<summary>B025–B048 · saved experiment views</summary>

![Thumbnail index B025–B048](research/progress-images/plates/compare-002.jpg)

- B025 · berkeley-campus-auto-landings-tiled/0- · [before](research/progress-images/baselines/ea9edd2adab16875232e.jpg) / [after](research/progress-images/baselines/b32aab4328dd30256be6.jpg)
- B026 · berkeley-campus-auto-landings-tiled/1- · [before](research/progress-images/baselines/4f5d5d314905295904a4.jpg) / [after](research/progress-images/baselines/08bc746be5e9bb30105b.jpg)
- B027 · berkeley-campus-barker/0- · [before](research/progress-images/baselines/3d4c89d84631161a17c3.jpg) / [after](research/progress-images/baselines/64b79c1165896ea9c13a.jpg)
- B028 · berkeley-campus-barker/1- · [before](research/progress-images/baselines/0ea4cb319e66e0de45f0.jpg) / [after](research/progress-images/baselines/b22e3619c9111231e70f.jpg)
- B029 · berkeley-campus-barker/comparison.jpg · [comparison](research/progress-images/baselines/3797d77c6e8cfc46a83e.jpg)
- B030 · berkeley-campus-bench-contacts/0- · [before](research/progress-images/baselines/1dadcdf9c060e1899dcc.jpg) / [after](research/progress-images/baselines/3d073ec40608995c3ac3.jpg)
- B031 · berkeley-campus-bench-contacts/1- · [before](research/progress-images/baselines/6bf157e43851ffb8e244.jpg) / [after](research/progress-images/baselines/f6bcaeb81ff8518c7132.jpg)
- B032 · berkeley-campus-bench-fittings/0- · [before](research/progress-images/baselines/2418ee64cb478d819cf7.jpg) / [after](research/progress-images/baselines/f39868e3a1560fdeecf3.jpg)
- B033 · berkeley-campus-bench-fittings/1- · [before](research/progress-images/baselines/a7c4d91ce67b198b6d97.jpg) / [after](research/progress-images/baselines/b88694fc153da0316de2.jpg)
- B034 · berkeley-campus-bench-fittings/bench-comparison.jpg · [comparison](research/progress-images/baselines/88341e866c1585e7a778.jpg)
- B035 · berkeley-campus-bench-soles/0- · [before](research/progress-images/baselines/d3dc11dddaa17e4f076e.jpg) / [after](research/progress-images/baselines/6744982f2997f0c33385.jpg)
- B036 · berkeley-campus-bench-soles/1- · [before](research/progress-images/baselines/401153004d6478c8fbb1.jpg) / [after](research/progress-images/baselines/cbc887b3e45e083dfa0e.jpg)
- B037 · berkeley-campus-bounded-facades/0- · [before](research/progress-images/baselines/834a2fe93c1f23187476.jpg) / [after](research/progress-images/baselines/f7d802932cd66a0c9d6f.jpg)
- B038 · berkeley-campus-brick-paving/0- · [before](research/progress-images/baselines/e27b3e17e21c36d68ee8.jpg) / [after](research/progress-images/baselines/5dd4686c2075faa6d94f.jpg)
- B039 · berkeley-campus-brick-paving/1- · [before](research/progress-images/baselines/20d65c79611d0a35742b.jpg) / [after](research/progress-images/baselines/8edc8b9cb4e83dba7d6d.jpg)
- B040 · berkeley-campus-brick-paving/comparison.jpg · [comparison](research/progress-images/baselines/51f3a1c3a27d3a1bb4d3.jpg)
- B041 · berkeley-campus-clearance-040/0- · [before](research/progress-images/baselines/fb3e6483c3e6bad53832.jpg) / [after](research/progress-images/baselines/e76830dc9cea4a51ece3.jpg)
- B042 · berkeley-campus-clearance-040/1- · [before](research/progress-images/baselines/9bca2888346dcd5595e8.jpg) / [after](research/progress-images/baselines/e254f171e01e122de984.jpg)
- B043 · berkeley-campus-court-auto/0- · [before](research/progress-images/baselines/6f783b14049939d306ff.jpg) / [after](research/progress-images/baselines/7f55d11efed891676105.jpg)
- B044 · berkeley-campus-court-auto/1- · [before](research/progress-images/baselines/5b55537304bfe067bf9b.jpg) / [after](research/progress-images/baselines/c0f9c2d5e9b01360c0e5.jpg)
- B045 · berkeley-campus-court-auto/2- · [before](research/progress-images/baselines/204499777de65328de35.jpg) / [after](research/progress-images/baselines/5c1690ce485102c55349.jpg)
- B046 · berkeley-campus-court-auto/3- · [before](research/progress-images/baselines/5ba35eb27b647583b893.jpg) / [after](research/progress-images/baselines/496858fdb274900bccf8.jpg)
- B047 · berkeley-campus-court-auto/comparison.jpg · [comparison](research/progress-images/baselines/1b8b3f04e14ba729e97f.jpg)
- B048 · berkeley-campus-court-auto-finish/0- · [before](research/progress-images/baselines/42aa915216fd6ff6acc2.jpg) / [after](research/progress-images/baselines/70788a28c7518ae51686.jpg)

</details>

<details>
<summary>B049–B072 · saved experiment views</summary>

![Thumbnail index B049–B072](research/progress-images/plates/compare-003.jpg)

- B049 · berkeley-campus-court-auto-finish/1- · [before](research/progress-images/baselines/5d67fc3afb404ddef320.jpg) / [after](research/progress-images/baselines/d7830d37fdaf540c0e59.jpg)
- B050 · berkeley-campus-court-auto-finish/2- · [before](research/progress-images/baselines/f31c525d663ba24f8ff4.jpg) / [after](research/progress-images/baselines/7da42db589dd911df0a1.jpg)
- B051 · berkeley-campus-court-auto-finish/3- · [before](research/progress-images/baselines/83ba9ebc40144fbe4726.jpg) / [after](research/progress-images/baselines/fc1a6a4c9190a06dbda4.jpg)
- B052 · berkeley-campus-court-auto-registered/comparison.jpg · [comparison](research/progress-images/baselines/8758c3b59b50d2882686.jpg)
- B053 · berkeley-campus-court-coral/0- · [before](research/progress-images/baselines/d15d51c75d3145083687.jpg) / [after](research/progress-images/baselines/f96d881d9316608720bc.jpg)
- B054 · berkeley-campus-court-coral/1- · [before](research/progress-images/baselines/d579d21fd801164ad238.jpg) / [after](research/progress-images/baselines/38c33ab4c82481f7a773.jpg)
- B055 · berkeley-campus-court-coral/2- · [before](research/progress-images/baselines/3d28910c2dd13cf5ee85.jpg) / [after](research/progress-images/baselines/05010469b8bf793e7bd3.jpg)
- B056 · berkeley-campus-court-coral/3- · [before](research/progress-images/baselines/329598858ab395eac269.jpg) / [after](research/progress-images/baselines/efd1ff10d37b1788d784.jpg)
- B057 · berkeley-campus-court-coral/comparison.jpg · [comparison](research/progress-images/baselines/529a8762834f766fc547.jpg)
- B058 · berkeley-campus-court-crowns/0- · [before](research/progress-images/baselines/990ad42dd6e1577774be.jpg) / [after](research/progress-images/baselines/466de3e33fdb29871b56.jpg)
- B059 · berkeley-campus-court-crowns/1- · [before](research/progress-images/baselines/f551f9a5df76bff0ab90.jpg) / [after](research/progress-images/baselines/4de18fa3d527e84b7e8a.jpg)
- B060 · berkeley-campus-court-crowns/comparison.jpg · [comparison](research/progress-images/baselines/acf83d25d6d755150f7a.jpg)
- B061 · berkeley-campus-court-plan-color/0- · [before](research/progress-images/baselines/7f7aef8d197339739ac2.jpg) / [after](research/progress-images/baselines/80b91b3be594fcacb9fd.jpg)
- B062 · berkeley-campus-court-plan-color/1- · [before](research/progress-images/baselines/2ae0d4213f9d44c43128.jpg) / [after](research/progress-images/baselines/3fb2358a9fedaee0f68f.jpg)
- B063 · berkeley-campus-court-plan-color/comparison.jpg · [comparison](research/progress-images/baselines/d841e3e2d8673ac91d0d.jpg)
- B064 · berkeley-campus-court-plan-shaded/0- · [before](research/progress-images/baselines/e8c537b8692f3d58d788.jpg) / [after](research/progress-images/baselines/589f4e901a28fa4fb5c2.jpg)
- B065 · berkeley-campus-court-plan-shaded/1- · [before](research/progress-images/baselines/16cd9ba8b0fc7f610872.jpg) / [after](research/progress-images/baselines/8f756220ebfa965a24fd.jpg)
- B066 · berkeley-campus-court-plan-shaded/comparison.jpg · [comparison](research/progress-images/baselines/3cd83ba39bd54bc210d0.jpg)
- B067 · berkeley-campus-court-plan-windows/0- · [before](research/progress-images/baselines/e6bffb888e7ecb346d4f.jpg) / [after](research/progress-images/baselines/f731b3214811bf335cab.jpg)
- B068 · berkeley-campus-court-plan-windows/1- · [before](research/progress-images/baselines/27d5a85dbb90082e3821.jpg) / [after](research/progress-images/baselines/c63455c238700aad3df9.jpg)
- B069 · berkeley-campus-court-plan-windows/comparison.jpg · [comparison](research/progress-images/baselines/e83b2bdc45a7ace5987c.jpg)
- B070 · berkeley-campus-court-setback/0- · [before](research/progress-images/baselines/efa9ad3c06b4972d2edf.jpg) / [after](research/progress-images/baselines/ada05feef96c30663fb9.jpg)
- B071 · berkeley-campus-court-setback/1- · [before](research/progress-images/baselines/07894a20647a4b44611b.jpg) / [after](research/progress-images/baselines/832afd4e146853b833bf.jpg)
- B072 · berkeley-campus-court-setback/comparison.jpg · [comparison](research/progress-images/baselines/246c3580d10a65cd5bb6.jpg)

</details>

<details>
<summary>B073–B096 · saved experiment views</summary>

![Thumbnail index B073–B096](research/progress-images/plates/compare-004.jpg)

- B073 · berkeley-campus-crest/0- · [before](research/progress-images/baselines/affc1af300fffa8cebb9.jpg) / [after](research/progress-images/baselines/96134604751870268510.jpg)
- B074 · berkeley-campus-crest/1- · [before](research/progress-images/baselines/1c728ea0207e841b915d.jpg) / [after](research/progress-images/baselines/11b7f89890add0cf2004.jpg)
- B075 · berkeley-campus-crest-ledge/0- · [before](research/progress-images/baselines/e5f8eedbfc064c2cb55a.jpg) / [after](research/progress-images/baselines/a4cd4f55e4f747abfc03.jpg)
- B076 · berkeley-campus-crest-ledge/1- · [before](research/progress-images/baselines/ae4cf03c654e1ee9921f.jpg) / [after](research/progress-images/baselines/89f765d69a7c8a2d1117.jpg)
- B077 · berkeley-campus-deck-clearance/0- · [before](research/progress-images/baselines/4cfd48d6dca0e8288899.jpg) / [after](research/progress-images/baselines/71f060a4108f065d1270.jpg)
- B078 · berkeley-campus-deck-clearance/1- · [before](research/progress-images/baselines/fb65aa337c1633f60538.jpg) / [after](research/progress-images/baselines/d86aa2c06d5476a3a133.jpg)
- B079 · berkeley-campus-depth-bays/0- · [before](research/progress-images/baselines/66b37ffec93824a84853.jpg) / [after](research/progress-images/baselines/d2417686d75a6f797a3a.jpg)
- B080 · berkeley-campus-depth-bays/comparison.jpg · [comparison](research/progress-images/baselines/aa1d408aeec18b5fb82a.jpg)
- B081 · berkeley-campus-dry-decks/0- · [before](research/progress-images/baselines/87f9000273cb1cc9f9d8.jpg) / [after](research/progress-images/baselines/e385399928b2de98f685.jpg)
- B082 · berkeley-campus-dry-decks/1- · [before](research/progress-images/baselines/bce3a049b11d9a534f35.jpg) / [after](research/progress-images/baselines/a439e7d2fd5c4bc79d2a.jpg)
- B083 · berkeley-campus-dry-decks/bridge-comparison.jpg · [comparison](research/progress-images/baselines/0cc23d45161443163337.jpg)
- B084 · berkeley-campus-entry-grilles/0- · [before](research/progress-images/baselines/ee52501cd61dc383ef9d.jpg) / [after](research/progress-images/baselines/309a420f623f21ba1f8b.jpg)
- B085 · berkeley-campus-entry-grilles/1- · [before](research/progress-images/baselines/2c8c9cff1fa77b40e29f.jpg) / [after](research/progress-images/baselines/ab6c332aa293b5d887e2.jpg)
- B086 · berkeley-campus-entry-piers/0- · [before](research/progress-images/baselines/06ec3108948bdd5496ba.jpg) / [after](research/progress-images/baselines/acedeee156a7fec99164.jpg)
- B087 · berkeley-campus-entry-piers/1- · [before](research/progress-images/baselines/a9f4bdd472862afae9ae.jpg) / [after](research/progress-images/baselines/20dcdf0a4afe4e84837c.jpg)
- B088 · berkeley-campus-entry-piers/comparison.jpg · [comparison](research/progress-images/baselines/f51c8e4ceca72a2946ad.jpg)
- B089 · berkeley-campus-evans-all-levels-3/0- · [before](research/progress-images/baselines/9391c47aad8d4ec0f58d.jpg) / [after](research/progress-images/baselines/136314bf3b5bf8a9c7fe.jpg)
- B090 · berkeley-campus-evans-all-levels-3/1- · [before](research/progress-images/baselines/fdfc26d07f58ad67476a.jpg) / [after](research/progress-images/baselines/2ab24110c581a3dacf80.jpg)
- B091 · berkeley-campus-evans-all-levels-3/comparison.jpg · [comparison](research/progress-images/baselines/60f3855cc5372dce6ccc.jpg)
- B092 · berkeley-campus-evans-crest/0- · [before](research/progress-images/baselines/a8a9302a7a39c556742a.jpg) / [after](research/progress-images/baselines/6bd57f8a507e18f7feaf.jpg)
- B093 · berkeley-campus-evans-crest/1- · [before](research/progress-images/baselines/3120738a8a83a6f6e952.jpg) / [after](research/progress-images/baselines/1d40deda24f983d74327.jpg)
- B094 · berkeley-campus-evans-envelope/0- · [before](research/progress-images/baselines/2cfc34207ed49ba9bdf0.jpg) / [after](research/progress-images/baselines/1b1431dbeb791921f246.jpg)
- B095 · berkeley-campus-evans-envelope/1- · [before](research/progress-images/baselines/a9c3512519bb18e3fc56.jpg) / [after](research/progress-images/baselines/83871f9150fbf63b8986.jpg)
- B096 · berkeley-campus-evans-layered-edge/0- · [before](research/progress-images/baselines/9c16bddbb9132d8f4bf6.jpg) / [after](research/progress-images/baselines/2e5d6aab034d35fcde22.jpg)

</details>

<details>
<summary>B097–B120 · saved experiment views</summary>

![Thumbnail index B097–B120](research/progress-images/plates/compare-005.jpg)

- B097 · berkeley-campus-evans-layered-edge/1- · [before](research/progress-images/baselines/1814ab0ff60637326aa6.jpg) / [after](research/progress-images/baselines/1d106db0e315a3592da2.jpg)
- B098 · berkeley-campus-evans-paired/0- · [before](research/progress-images/baselines/07428c95e19cb9be21a4.jpg) / [after](research/progress-images/baselines/03c683a0339c16014386.jpg)
- B099 · berkeley-campus-evans-paired/1- · [before](research/progress-images/baselines/1be7e7aae180fbca6e74.jpg) / [after](research/progress-images/baselines/9439c248c40955223776.jpg)
- B100 · berkeley-campus-evans-paired/paired-comparison.jpg · [comparison](research/progress-images/baselines/c790a8cc6250f6ac3383.jpg)
- B101 · berkeley-campus-evans-south-windows/0- · [before](research/progress-images/baselines/9a08f8df00a3a27a7273.jpg) / [after](research/progress-images/baselines/510a30566509c599418e.jpg)
- B102 · berkeley-campus-evans-south-windows/1- · [before](research/progress-images/baselines/530a64be4ad932106791.jpg) / [after](research/progress-images/baselines/45121dfd96203f513d44.jpg)
- B103 · berkeley-campus-evans-south-windows/comparison.jpg · [comparison](research/progress-images/baselines/a34615cd2d900213a20d.jpg)
- B104 · berkeley-campus-evans-two-views/0- · [before](research/progress-images/baselines/75dfc61ed99d1c08dff9.jpg) / [after](research/progress-images/baselines/e7875ec5c1272e6ae341.jpg)
- B105 · berkeley-campus-evans-two-views/1- · [before](research/progress-images/baselines/f9239ff4f0927de2a365.jpg) / [after](research/progress-images/baselines/15cd80be16f830eafe70.jpg)
- B106 · berkeley-campus-evans-two-views/west-comparison.jpg · [comparison](research/progress-images/baselines/9e2222ef924ce4775ec1.jpg)
- B107 · berkeley-campus-evans-window-bays/0- · [before](research/progress-images/baselines/080eb39aa9e4d8058f0c.jpg) / [after](research/progress-images/baselines/96f72a715c230e51e61c.jpg)
- B108 · berkeley-campus-evans-window-bays/1- · [before](research/progress-images/baselines/b0cee5e0199a5aa54e68.jpg) / [after](research/progress-images/baselines/56ea2562debce4087336.jpg)
- B109 · berkeley-campus-facade-depth/0- · [before](research/progress-images/baselines/86bf0bb7ff851727a8f8.jpg) / [after](research/progress-images/baselines/6cddbf5179bee8bacac6.jpg)
- B110 · berkeley-campus-facade-depth/comparison.jpg · [comparison](research/progress-images/baselines/29ec70e8ce64ae8f4c36.jpg)
- B111 · berkeley-campus-fluted-entry/0- · [before](research/progress-images/baselines/7c142dad28a16717c0b5.jpg) / [after](research/progress-images/baselines/f0626661bc62b94ffa46.jpg)
- B112 · berkeley-campus-fluted-entry/1- · [before](research/progress-images/baselines/9cf9cd0bc36cee40f42d.jpg) / [after](research/progress-images/baselines/3c84c5010fe88f4fc31d.jpg)
- B113 · berkeley-campus-grass-fit/0- · [before](research/progress-images/baselines/a17b92361c3525bb45d4.jpg) / [after](research/progress-images/baselines/b2d00ca265adaf92be86.jpg)
- B114 · berkeley-campus-grass-fit/1- · [before](research/progress-images/baselines/634b72ebfb4a9cd4ae00.jpg) / [after](research/progress-images/baselines/aec3430950be1f18ea39.jpg)
- B115 · berkeley-campus-hedges/0- · [before](research/progress-images/baselines/0c83e245521cdf6feb71.jpg) / [after](research/progress-images/baselines/3955592353e431433b93.jpg)
- B116 · berkeley-campus-hedges/comparison.jpg · [comparison](research/progress-images/baselines/d038d79a8b64500c79aa.jpg)
- B117 · berkeley-campus-hildebrand/0- · [before](research/progress-images/baselines/fc2e480529afff96ce26.jpg) / [after](research/progress-images/baselines/fb2d10625023da643ec1.jpg)
- B118 · berkeley-campus-hildebrand/1- · [before](research/progress-images/baselines/011841ba3a1c35860cd3.jpg) / [after](research/progress-images/baselines/2e7d270bee806ff7a723.jpg)
- B119 · berkeley-campus-hildebrand/comparison.jpg · [comparison](research/progress-images/baselines/245fcea60d347d94b1a1.jpg)
- B120 · berkeley-campus-igi/0- · [before](research/progress-images/baselines/2eada87177ae168eb75e.jpg) / [after](research/progress-images/baselines/fc811a0b53363d46d7b7.jpg)

</details>

<details>
<summary>B121–B144 · saved experiment views</summary>

![Thumbnail index B121–B144](research/progress-images/plates/compare-006.jpg)

- B121 · berkeley-campus-igi/1- · [before](research/progress-images/baselines/b9ff1a3690ec5a1a4f39.jpg) / [after](research/progress-images/baselines/002161d47e77fd728265.jpg)
- B122 · berkeley-campus-igi/igi-comparison.jpg · [comparison](research/progress-images/baselines/fcbbfe130574b90440d7.jpg)
- B123 · berkeley-campus-independent-water/0- · [before](research/progress-images/baselines/a904ced7b0cd4df77fb7.jpg) / [after](research/progress-images/baselines/8bbe9782962a8bd99882.jpg)
- B124 · berkeley-campus-independent-water/1- · [before](research/progress-images/baselines/b16075320695278e71ad.jpg) / [after](research/progress-images/baselines/8fb06b59420038ccd89c.jpg)
- B125 · berkeley-campus-independent-water/bridge-comparison.jpg · [comparison](research/progress-images/baselines/b7399508b70794a68230.jpg)
- B126 · berkeley-campus-joined-decks/0- · [before](research/progress-images/baselines/9c3a9bb64f6ec60c8534.jpg) / [after](research/progress-images/baselines/01da6d85d475dae2c283.jpg)
- B127 · berkeley-campus-joined-decks/1- · [before](research/progress-images/baselines/3fd94bdd217eeca5d2b3.jpg) / [after](research/progress-images/baselines/27f9f6aac40a93c393e1.jpg)
- B128 · berkeley-campus-library-bridge/0- · [before](research/progress-images/baselines/2e8836a8232bd531ecb6.jpg) / [after](research/progress-images/baselines/d8173216147231bb4e51.jpg)
- B129 · berkeley-campus-library-bridge/1- · [before](research/progress-images/baselines/7af56cb78fef90b963cd.jpg) / [after](research/progress-images/baselines/a60f73dbbb8b12ff9190.jpg)
- B130 · berkeley-campus-library-bridge/compare-0.jpg · [comparison](research/progress-images/baselines/9bc08b07d730859ef3df.jpg)
- B131 · berkeley-campus-library-bridge/compare-1.jpg · [comparison](research/progress-images/baselines/19a4f563604141468d2c.jpg)
- B132 · berkeley-campus-library-deck/0- · [before](research/progress-images/baselines/11b384d346dc4a63b684.jpg) / [after](research/progress-images/baselines/4ae3a8f9a0a758fdfc9c.jpg)
- B133 · berkeley-campus-library-deck/1- · [before](research/progress-images/baselines/eebd70ae51412024a1a6.jpg) / [after](research/progress-images/baselines/f4afaa0fe3010b8ac719.jpg)
- B134 · berkeley-campus-library-deck/comparison.jpg · [comparison](research/progress-images/baselines/d724bcc19104fc91c4ca.jpg)
- B135 · berkeley-campus-measured-joins/0- · [before](research/progress-images/baselines/6261c42a2e7045f71de2.jpg) / [after](research/progress-images/baselines/d37041f9791042a417dc.jpg)
- B136 · berkeley-campus-measured-joins/1- · [before](research/progress-images/baselines/a7e2c40b19c394c1a5be.jpg) / [after](research/progress-images/baselines/cd83a441550ce77a9f9f.jpg)
- B137 · berkeley-campus-outline-water/0- · [before](research/progress-images/baselines/d67109f20b806bad1024.jpg) / [after](research/progress-images/baselines/feba5a1ff69e409d4a7a.jpg)
- B138 · berkeley-campus-outline-water/1- · [before](research/progress-images/baselines/d9a3d58abb95b8343e2d.jpg) / [after](research/progress-images/baselines/230ccf4c7df0a42a0729.jpg)
- B139 · berkeley-campus-outline-water/bridge-comparison.jpg · [comparison](research/progress-images/baselines/ccf9fcacc59ae1803f73.jpg)
- B140 · berkeley-campus-parapet-cap/0- · [before](research/progress-images/baselines/b0c4a1d661a6aeef7f21.jpg) / [after](research/progress-images/baselines/1d424246a9fce70b8efb.jpg)
- B141 · berkeley-campus-parapet-cap/1- · [before](research/progress-images/baselines/817508761943fc44c218.jpg) / [after](research/progress-images/baselines/1bdbf751f7b99d0a27ab.jpg)
- B142 · berkeley-campus-plaza-grass/0- · [before](research/progress-images/baselines/5ba92a6d7c6bef9de6a1.jpg) / [after](research/progress-images/baselines/263fb0e66a955d9b434d.jpg)
- B143 · berkeley-campus-plaza-grass/1- · [before](research/progress-images/baselines/ed6c9ff108f8770edd45.jpg) / [after](research/progress-images/baselines/e04c8383a7be5e41304d.jpg)
- B144 · berkeley-campus-plaza-grass/plaza-comparison.jpg · [comparison](research/progress-images/baselines/2b2e6b556fd083d91aac.jpg)

</details>

<details>
<summary>B145–B168 · saved experiment views</summary>

![Thumbnail index B145–B168](research/progress-images/plates/compare-007.jpg)

- B145 · berkeley-campus-pool-trial/0- · [before](research/progress-images/baselines/9635dd52cb51a98ef047.jpg) / [after](research/progress-images/baselines/396abb0cd20ac0a1276d.jpg)
- B146 · berkeley-campus-pool-trial/1- · [before](research/progress-images/baselines/f6e5490fa1ae34daecd6.jpg) / [after](research/progress-images/baselines/422c8e39d9a25cb00380.jpg)
- B147 · berkeley-campus-pool-trial/comparison.jpg · [comparison](research/progress-images/baselines/bdcf0f1488c1e8a4b404.jpg)
- B148 · berkeley-campus-rail-contacts/0- · [before](research/progress-images/baselines/b3745075c3906a6ddcab.jpg) / [after](research/progress-images/baselines/c944adb4e87ebdd0d7eb.jpg)
- B149 · berkeley-campus-rail-contacts/1- · [before](research/progress-images/baselines/5b500fa9be2ef057db4f.jpg) / [after](research/progress-images/baselines/d91b589db2db421946ed.jpg)
- B150 · berkeley-campus-recesses/comparison.jpg · [comparison](research/progress-images/baselines/74390aa64eb81073e6ad.jpg)
- B151 · berkeley-campus-rectangular-weill/0- · [before](research/progress-images/baselines/dd284c5a33c591a9f952.jpg) / [after](research/progress-images/baselines/a5405cba00965e64c3f1.jpg)
- B152 · berkeley-campus-rectangular-weill/1- · [before](research/progress-images/baselines/981218056365140a0f45.jpg) / [after](research/progress-images/baselines/fb8322aa73d8b3c002ee.jpg)
- B153 · berkeley-campus-rectangular-weill/comparison.jpg · [comparison](research/progress-images/baselines/e327b68ec46d6a8b3e76.jpg)
- B154 · berkeley-campus-seated-posts/0- · [before](research/progress-images/baselines/491e9e509f730a721cac.jpg) / [after](research/progress-images/baselines/28b1619d3525a55696f5.jpg)
- B155 · berkeley-campus-seated-posts/1- · [before](research/progress-images/baselines/2642d5544525be8836fa.jpg) / [after](research/progress-images/baselines/ed0e0539c5130b6b2890.jpg)
- B156 · berkeley-campus-seated-transfer/0- · [before](research/progress-images/baselines/0acf67349b3b2389f993.jpg) / [after](research/progress-images/baselines/1cc35210000895876ec6.jpg)
- B157 · berkeley-campus-seated-transfer/comparison.jpg · [comparison](research/progress-images/baselines/4270707d24b4e7f1e30a.jpg)
- B158 · berkeley-campus-solid-transfer/0- · [before](research/progress-images/baselines/93476ae384f55f8c2ccd.jpg) / [after](research/progress-images/baselines/52a2a5440d81b6bffc64.jpg)
- B159 · berkeley-campus-supported-flight/0- · [before](research/progress-images/baselines/550a43821840637042a6.jpg) / [after](research/progress-images/baselines/226b09048b057b0b50cb.jpg)
- B160 · berkeley-campus-supported-flight/1- · [before](research/progress-images/baselines/bd9ef4c18f822767a995.jpg) / [after](research/progress-images/baselines/a2f7e4978108f795b547.jpg)
- B161 · berkeley-campus-terrace-fit/0- · [before](research/progress-images/baselines/dffa0dd544250ea2d45b.jpg) / [after](research/progress-images/baselines/749be543f2c8228c016d.jpg)
- B162 · berkeley-campus-terrace-fit/1- · [before](research/progress-images/baselines/60739a7b8a914b5ed421.jpg) / [after](research/progress-images/baselines/f667462e634840cacef9.jpg)
- B163 · berkeley-campus-terrace-survey/0- · [before](research/progress-images/baselines/074981dbb65a3b61e11c.jpg) / [after](research/progress-images/baselines/037163751ab7d77e0fd0.jpg)
- B164 · berkeley-campus-terrace-survey/1- · [before](research/progress-images/baselines/a61bd310a10c6e914a30.jpg) / [after](research/progress-images/baselines/f94ba18606d2153b42d2.jpg)
- B165 · berkeley-campus-terrace-survey/terrace-comparison.jpg · [comparison](research/progress-images/baselines/8d8f4b11c246c9ce006d.jpg)
- B166 · berkeley-campus-three-facades/0- · [before](research/progress-images/baselines/ed820b03a7a690002136.jpg) / [after](research/progress-images/baselines/7154be4684f9880e5cf2.jpg)
- B167 · berkeley-campus-three-facades/1- · [before](research/progress-images/baselines/dacfb9ff8c839cc4a948.jpg) / [after](research/progress-images/baselines/701056b27503c273d5ab.jpg)
- B168 · berkeley-campus-transferred-pocket-v2/0- · [before](research/progress-images/baselines/eefe493d0e65b3d0be49.jpg) / [after](research/progress-images/baselines/25578a5e438698c34a16.jpg)

</details>

<details>
<summary>B169–B192 · saved experiment views</summary>

![Thumbnail index B169–B192](research/progress-images/plates/compare-008.jpg)

- B169 · berkeley-campus-transferred-pocket-v2/comparison.jpg · [comparison](research/progress-images/baselines/52d6b3f4738b3d932134.jpg)
- B170 · berkeley-campus-transferred-stair/0- · [before](research/progress-images/baselines/09a6faeb5d4c493eabb7.jpg) / [after](research/progress-images/baselines/77541ed9cfd5ae391e2c.jpg)
- B171 · berkeley-campus-transferred-stair/comparison.jpg · [comparison](research/progress-images/baselines/f6ea70fde24904707e40.jpg)
- B172 · berkeley-campus-two-facades/0- · [before](research/progress-images/baselines/eaff0e086747898666ba.jpg) / [after](research/progress-images/baselines/2b5e947cd21cbcd83931.jpg)
- B173 · berkeley-campus-two-facades/1- · [before](research/progress-images/baselines/e9fd7253f32a45dcc52f.jpg) / [after](research/progress-images/baselines/24a4151472dcee2f1eff.jpg)
- B174 · berkeley-campus-upper-doors/0- · [before](research/progress-images/baselines/0dc0447fb06792f380b3.jpg) / [after](research/progress-images/baselines/b57a2743ceab7dca1e80.jpg)
- B175 · berkeley-campus-upper-doors/1- · [before](research/progress-images/baselines/76d3dcb2c2d35ec08321.jpg) / [after](research/progress-images/baselines/7c03fcdab75eca1343d7.jpg)
- B176 · berkeley-campus-upper-doors/bancroft-comparison.jpg · [comparison](research/progress-images/baselines/c7afb017fe08bffdd6a1.jpg)
- B177 · berkeley-campus-upper-doors/comparison.jpg · [comparison](research/progress-images/baselines/6ae2437d95f111d82b29.jpg)
- B178 · berkeley-campus-valley-approach/0- · [before](research/progress-images/baselines/530aa2828d9be9db9d8b.jpg) / [after](research/progress-images/baselines/0cbfee694949b7a3cb70.jpg)
- B179 · berkeley-campus-valley-approach/1- · [before](research/progress-images/baselines/dcdf11ba1eea8a07037d.jpg) / [after](research/progress-images/baselines/1db888931ea1e78d295c.jpg)
- B180 · berkeley-campus-valley-bays/0- · [before](research/progress-images/baselines/5b934729961f6e27e504.jpg) / [after](research/progress-images/baselines/26f3a18bdfe670be5462.jpg)
- B181 · berkeley-campus-valley-bays/1- · [before](research/progress-images/baselines/7e3a724982b2e53917b3.jpg) / [after](research/progress-images/baselines/fb8e50b91047498a18bd.jpg)
- B182 · berkeley-campus-valley-bays/comparison.jpg · [comparison](research/progress-images/baselines/64e536e798e1b4ba7977.jpg)
- B183 · berkeley-campus-valley-canopies/0- · [before](research/progress-images/baselines/c2a29ad31c68ca32a711.jpg) / [after](research/progress-images/baselines/563778d0ec057433bec2.jpg)
- B184 · berkeley-campus-valley-canopies/1- · [before](research/progress-images/baselines/3544517875cd34b019c6.jpg) / [after](research/progress-images/baselines/f3bf9935adcc49111abd.jpg)
- B185 · berkeley-campus-valley-entries/0- · [before](research/progress-images/baselines/1b84744719247748b3d0.jpg) / [after](research/progress-images/baselines/42a8de7438270e49e928.jpg)
- B186 · berkeley-campus-valley-entries/1- · [before](research/progress-images/baselines/0717fbc833b315938393.jpg) / [after](research/progress-images/baselines/89af0bc12191e9eff708.jpg)
- B187 · berkeley-campus-wall-colors/0- · [before](research/progress-images/baselines/5db829986f95617330d8.jpg) / [after](research/progress-images/baselines/78517c6e7608058bc118.jpg)
- B188 · berkeley-campus-wall-colors/1- · [before](research/progress-images/baselines/0d4cb0f13ad910ca48fa.jpg) / [after](research/progress-images/baselines/347a7f216f1c88e60485.jpg)
- B189 · berkeley-campus-wall-colors/comparison.jpg · [comparison](research/progress-images/baselines/990a5f51774655c4954b.jpg)
- B190 · berkeley-campus-wall-terraces/0- · [before](research/progress-images/baselines/5fbb091d95f4806794d8.jpg) / [after](research/progress-images/baselines/9d0a002e0b4f49f60359.jpg)
- B191 · berkeley-campus-wall-terraces/1- · [before](research/progress-images/baselines/a36811d6ccb56a8db006.jpg) / [after](research/progress-images/baselines/77b829b10dab9edff7b0.jpg)
- B192 · berkeley-campus-weill/0- · [before](research/progress-images/baselines/7be5b1dbf5d317f2512b.jpg) / [after](research/progress-images/baselines/7532470834d7e1973e4f.jpg)

</details>

<details>
<summary>B193–B216 · saved experiment views</summary>

![Thumbnail index B193–B216](research/progress-images/plates/compare-009.jpg)

- B193 · berkeley-campus-weill/1- · [before](research/progress-images/baselines/a4bac1fc5fe3403ac7ff.jpg) / [after](research/progress-images/baselines/806b04e7641adcc962cb.jpg)
- B194 · berkeley-campus-weill/weill-comparison.jpg · [comparison](research/progress-images/baselines/f9a2bc0c6d14e600569a.jpg)
- B195 · berkeley-clock-belfry/0- · [before](research/progress-images/baselines/faeb3708c50f55aa5d62.jpg) / [after](research/progress-images/baselines/9a7c13d5243c45618b91.jpg)
- B196 · berkeley-clock-belfry/belfry-comparison.jpg · [comparison](research/progress-images/baselines/fbd9adb16110ff04cabf.jpg)
- B197 · berkeley-clock-tower/0- · [before](research/progress-images/baselines/735465c7975fe0981d11.jpg) / [after](research/progress-images/baselines/4d2bd3d86a5f75d12cad.jpg)
- B198 · berkeley-clock-tower-shared/0- · [before](research/progress-images/baselines/882185a8382afa8be55d.jpg) / [after](research/progress-images/baselines/51e4deb273359f99f57b.jpg)
- B199 · berkeley-clock-tower-shared/tower-comparison.jpg · [comparison](research/progress-images/baselines/4b8b4942fc29b9690e3c.jpg)
- B200 · berkeley-column-capitals/0- · [before](research/progress-images/baselines/5ce739db399f777c9c62.jpg) / [after](research/progress-images/baselines/0d7670f1fb7d0f532b20.jpg)
- B201 · berkeley-column-capitals/1- · [before](research/progress-images/baselines/e7e2470e445d1c88c2df.jpg) / [after](research/progress-images/baselines/cc8eccdd0111522d4746.jpg)
- B202 · berkeley-column-capitals/comparison.jpg · [comparison](research/progress-images/baselines/d4138563e4c4b6d2a8a2.jpg)
- B203 · berkeley-connected-landings/magnes-view/0- · [before](research/progress-images/baselines/16856a48f21e5b704183.jpg) / [after](research/progress-images/baselines/2ec7730ea90daba016da.jpg)
- B204 · berkeley-courtyard-check/0- · [before](research/progress-images/baselines/539303b7de060901230a.jpg) / [after](research/progress-images/baselines/bdd833c06685ac8dc830.jpg)
- B205 · berkeley-courtyard-check/1- · [before](research/progress-images/baselines/793fee68fe45e0e709d9.jpg) / [after](research/progress-images/baselines/1ca90501a222df678ce3.jpg)
- B206 · berkeley-covered-bays/0- · [before](research/progress-images/baselines/8801d36d2aee8e93e1b9.jpg) / [after](research/progress-images/baselines/0fe22b9ffcc99ccc10be.jpg)
- B207 · berkeley-covered-bays/1- · [before](research/progress-images/baselines/57e67b25c5e9885bdb79.jpg) / [after](research/progress-images/baselines/36bb952bd0dde0ae460b.jpg)
- B208 · berkeley-covered-bays/2- · [before](research/progress-images/baselines/2a97f07e99ae87fc3cc5.jpg) / [after](research/progress-images/baselines/bc952d2d882403b641b7.jpg)
- B209 · berkeley-covered-entries/0- · [before](research/progress-images/baselines/b81e01996a7709b77108.jpg) / [after](research/progress-images/baselines/0422b95aa6be2c96af91.jpg)
- B210 · berkeley-covered-entries/1- · [before](research/progress-images/baselines/1a438fc2737fcc313d78.jpg) / [after](research/progress-images/baselines/5f9c626e585ec7229e13.jpg)
- B211 · berkeley-covered-entries/comparison.jpg · [comparison](research/progress-images/baselines/4b84e6924d4148b72992.jpg)
- B212 · berkeley-covered-floor/0- · [before](research/progress-images/baselines/3a840d9b1a166d1b6e4b.jpg) / [after](research/progress-images/baselines/b52182a4635b31736080.jpg)
- B213 · berkeley-covered-floor/1- · [before](research/progress-images/baselines/c02f70b211735ad8cff5.jpg) / [after](research/progress-images/baselines/fdd9029b43179412cd96.jpg)
- B214 · berkeley-covered-floor/2- · [before](research/progress-images/baselines/61514de081e52a554f85.jpg) / [after](research/progress-images/baselines/3ef24cb7e04ea54faff0.jpg)
- B215 · berkeley-covered-ring/0- · [before](research/progress-images/baselines/75845da5f19be4e59e85.jpg) / [after](research/progress-images/baselines/03ff7726fbf40595f444.jpg)
- B216 · berkeley-covered-ring/1- · [before](research/progress-images/baselines/9d7b4f2d04bddb31474d.jpg) / [after](research/progress-images/baselines/5bb15986579214f40f05.jpg)

</details>

<details>
<summary>B217–B240 · saved experiment views</summary>

![Thumbnail index B217–B240](research/progress-images/plates/compare-010.jpg)

- B217 · berkeley-covered-ring/comparison.jpg · [comparison](research/progress-images/baselines/ca1959cf538fb9f060a0.jpg)
- B218 · berkeley-covered-sill/0- · [before](research/progress-images/baselines/17df7b1100beda343a8b.jpg) / [after](research/progress-images/baselines/003847b1f709aca6717f.jpg)
- B219 · berkeley-covered-sill/1- · [before](research/progress-images/baselines/279a8675b371a258f7d8.jpg) / [after](research/progress-images/baselines/a233272c66c0492fa167.jpg)
- B220 · berkeley-covered-sill/2- · [before](research/progress-images/baselines/352f15b0350e882bbcfa.jpg) / [after](research/progress-images/baselines/46ec595a20fb77053d0d.jpg)
- B221 · berkeley-covered-sill/comparison.jpg · [comparison](research/progress-images/baselines/67ca8051f9519810e541.jpg)
- B222 · berkeley-curb-joins/0- · [before](research/progress-images/baselines/19476c72c19a466c68f5.jpg) / [after](research/progress-images/baselines/e4cbeb17a7f1e74b2ce3.jpg)
- B223 · berkeley-curb-joins/comparison.jpg · [comparison](research/progress-images/baselines/7010d5399455a4bb88a1.jpg)
- B224 · berkeley-curb-width-local/0- · [before](research/progress-images/baselines/77b55e6757b0ab30e326.jpg) / [after](research/progress-images/baselines/0b9cff50346ef5466ef4.jpg)
- B225 · berkeley-curb-width-local/comparison.jpg · [comparison](research/progress-images/baselines/772e2ede46e97eb88036.jpg)
- B226 · berkeley-curb-width-transfer/0- · [before](research/progress-images/baselines/c81407362fff12b0abaf.jpg) / [after](research/progress-images/baselines/e263f4bbfcc5dae3d7a3.jpg)
- B227 · berkeley-depth-continuous/0- · [before](research/progress-images/baselines/b561728c72e00c132e98.jpg) / [after](research/progress-images/baselines/19c5ada488ebdd5b6290.jpg)
- B228 · berkeley-depth-continuous/comparison.jpg · [comparison](research/progress-images/baselines/ee8791e1e9fcfb9bcb11.jpg)
- B229 · berkeley-depth-wall-2/0- · [before](research/progress-images/baselines/96c19117a0b414efa1c3.jpg) / [after](research/progress-images/baselines/ab57b89778bea2992d8b.jpg)
- B230 · berkeley-depth-wall-2/comparison.jpg · [comparison](research/progress-images/baselines/dd8c67912d7e266e53a6.jpg)
- B231 · berkeley-door-normals/0- · [before](research/progress-images/baselines/d03384bf218b62b53aac.jpg) / [after](research/progress-images/baselines/1b28a6ec60f902724fb9.jpg)
- B232 · berkeley-door-normals/1- · [before](research/progress-images/baselines/5e4f72efd59105cdc243.jpg) / [after](research/progress-images/baselines/5f1d9ebaeb3a2d70e53b.jpg)
- B233 · berkeley-door-normals/door-comparison.jpg · [comparison](research/progress-images/baselines/785003f9044e5e7e519a.jpg)
- B234 · berkeley-door-paving-view/0- · [before](research/progress-images/baselines/3fbc8c877eb863c063e1.jpg) / [after](research/progress-images/baselines/6ca252ae40ec2e48f7df.jpg)
- B235 · berkeley-door-paving-view/1- · [before](research/progress-images/baselines/e6c6c7df10042a72d4d8.jpg) / [after](research/progress-images/baselines/a1f334ba55e7d4af8473.jpg)
- B236 · berkeley-door-paving-view/door-comparison.jpg · [comparison](research/progress-images/baselines/390be4545a1053b254c3.jpg)
- B237 · berkeley-entrance-route-view/0- · [before](research/progress-images/baselines/28a04aa9a4b62aac9345.jpg) / [after](research/progress-images/baselines/59487e1474bf52bfa0bd.jpg)
- B238 · berkeley-fence-rails/0- · [before](research/progress-images/baselines/f2ca31a90738b3e2bc3a.jpg) / [after](research/progress-images/baselines/4cad71fe8b55023a74c0.jpg)
- B239 · berkeley-fence-rails/comparison.jpg · [comparison](research/progress-images/baselines/8dca668da148cda277fb.jpg)
- B240 · berkeley-fitted-sills/0- · [before](research/progress-images/baselines/fc2373622699ece9d51a.jpg) / [after](research/progress-images/baselines/0b95d53bfa5508e05dce.jpg)

</details>

<details>
<summary>B241–B264 · saved experiment views</summary>

![Thumbnail index B241–B264](research/progress-images/plates/compare-011.jpg)

- B241 · berkeley-gallery/0- · [before](research/progress-images/baselines/eafec72b690edd013f13.jpg) / [after](research/progress-images/baselines/fbeea3ba05fa09e35ecb.jpg)
- B242 · berkeley-gallery/1- · [before](research/progress-images/baselines/88f3017ee9ef412712a2.jpg) / [after](research/progress-images/baselines/eca7801f363f63b24f4b.jpg)
- B243 · berkeley-gallery/comparison.jpg · [comparison](research/progress-images/baselines/c81d5bc361b63880815d.jpg)
- B244 · berkeley-gallery-approach/0- · [before](research/progress-images/baselines/52ffd4ea8da4536a2f91.jpg) / [after](research/progress-images/baselines/42b5e6aba6c39805230d.jpg)
- B245 · berkeley-gallery-approach/comparison.jpg · [comparison](research/progress-images/baselines/109f5d32175506298662.jpg)
- B246 · berkeley-gallery-connector/0- · [before](research/progress-images/baselines/ddaebb1600585c735869.jpg) / [after](research/progress-images/baselines/00a6e93fb964336bc269.jpg)
- B247 · berkeley-gallery-connector/comparison.jpg · [comparison](research/progress-images/baselines/aea39efae8426cadaa3b.jpg)
- B248 · berkeley-gallery-filled-landing/0- · [before](research/progress-images/baselines/6b8f7dbaf25efae95a7f.jpg) / [after](research/progress-images/baselines/e45373b7fb8dc0a6bca8.jpg)
- B249 · berkeley-gallery-filled-landing/comparison.jpg · [comparison](research/progress-images/baselines/330e0c2ceacf830d41b9.jpg)
- B250 · berkeley-gallery-floor/0- · [before](research/progress-images/baselines/b75ff6408529217ccf9f.jpg) / [after](research/progress-images/baselines/5e0590ed9f79f21a0bf8.jpg)
- B251 · berkeley-gallery-floor/1- · [before](research/progress-images/baselines/a9ce2a098aa46d3efc49.jpg) / [after](research/progress-images/baselines/d151da4e80b103ca6b3b.jpg)
- B252 · berkeley-gallery-floor/comparison.jpg · [comparison](research/progress-images/baselines/8dc8609fa6dae62dfcdc.jpg)
- B253 · berkeley-gallery-fusion--1/0- · [before](research/progress-images/baselines/b23f2ab1c761dc21bba7.jpg) / [after](research/progress-images/baselines/b0f17a50b497fd8bee19.jpg)
- B254 · berkeley-gallery-fusion--1/comparison.jpg · [comparison](research/progress-images/baselines/e717e1477c9f682dc04f.jpg)
- B255 · berkeley-gallery-landing/0- · [before](research/progress-images/baselines/8591a590e2f427f06293.jpg) / [after](research/progress-images/baselines/5b765cc16d177e9c4b73.jpg)
- B256 · berkeley-gallery-landing/comparison.jpg · [comparison](research/progress-images/baselines/1d1bc42709f52efde0b7.jpg)
- B257 · berkeley-grandstand-bank-tiles/0- · [before](research/progress-images/baselines/cebbca2f192f70eb6114.jpg) / [after](research/progress-images/baselines/7752a3a871b6090f623e.jpg)
- B258 · berkeley-grandstand-bank-tiles/1- · [before](research/progress-images/baselines/a42b5bc1dcc21556a12a.jpg) / [after](research/progress-images/baselines/992a92016756fa13c47b.jpg)
- B259 · berkeley-grandstand-bank-tiles/2- · [before](research/progress-images/baselines/ff590b7cdf2dc144057e.jpg) / [after](research/progress-images/baselines/fc6fc430824508778e33.jpg)
- B260 · berkeley-grandstand-bank-tiles/3- · [before](research/progress-images/baselines/59027ce67a44a2a682ee.jpg) / [after](research/progress-images/baselines/234f491f6a58b2b261ae.jpg)
- B261 · berkeley-grandstand-bank-tiles/comparison.jpg · [comparison](research/progress-images/baselines/0f51c47c24b44564bd0d.jpg)
- B262 · berkeley-grandstand-sloped/0- · [before](research/progress-images/baselines/4593142fe746ad5dedb0.jpg) / [after](research/progress-images/baselines/851ee504e6cce03ef825.jpg)
- B263 · berkeley-grandstand-sloped/1- · [before](research/progress-images/baselines/917eee4ee55db346f696.jpg) / [after](research/progress-images/baselines/4031ffe01f603e48b132.jpg)
- B264 · berkeley-grandstand-sloped/2- · [before](research/progress-images/baselines/208f9ea5cd995668b74d.jpg) / [after](research/progress-images/baselines/60f16f0aad57b4b4035f.jpg)

</details>

<details>
<summary>B265–B288 · saved experiment views</summary>

![Thumbnail index B265–B288](research/progress-images/plates/compare-012.jpg)

- B265 · berkeley-grandstand-sloped/3- · [before](research/progress-images/baselines/5bbec5885e5fb391ccc9.jpg) / [after](research/progress-images/baselines/e4e84796ba436b3966f3.jpg)
- B266 · berkeley-grandstand-sloped/comparison.jpg · [comparison](research/progress-images/baselines/e0e4fa2b15d50a49048a.jpg)
- B267 · berkeley-grandstand-tiers/0- · [before](research/progress-images/baselines/a3fdd9911ff2fcdd3f71.jpg) / [after](research/progress-images/baselines/a404d8efdbfabeed02cc.jpg)
- B268 · berkeley-grandstand-tiers/1- · [before](research/progress-images/baselines/9bf1bce36489467086b6.jpg) / [after](research/progress-images/baselines/0e9d20690db25c29300a.jpg)
- B269 · berkeley-grandstand-tiers/2- · [before](research/progress-images/baselines/29e5c891dc08d305b9f6.jpg) / [after](research/progress-images/baselines/ccca1730b6110a112cbf.jpg)
- B270 · berkeley-grandstand-tiers/3- · [before](research/progress-images/baselines/a178b320c122ed50cba9.jpg) / [after](research/progress-images/baselines/1dfc2fab68b71f7ed155.jpg)
- B271 · berkeley-grandstand-tiers/comparison.jpg · [comparison](research/progress-images/baselines/08d93f1ea4666cc311d1.jpg)
- B272 · berkeley-greenhouse-ridged/0- · [before](research/progress-images/baselines/2c86d08835931922e409.jpg) / [after](research/progress-images/baselines/c1d01958e6ec772b172f.jpg)
- B273 · berkeley-greenhouse-ridged/comparison.jpg · [comparison](research/progress-images/baselines/e5c74d6e9cfc9032de76.jpg)
- B274 · berkeley-groundcover-canopy/campus-comparison.jpg · [comparison](research/progress-images/baselines/e3128536b0e44318a220.jpg)
- B275 · berkeley-hearst-conform-finish/0- · [before](research/progress-images/baselines/2445ad8a3edb612cfe1f.jpg) / [after](research/progress-images/baselines/d58f1e8cb8fce3fa7526.jpg)
- B276 · berkeley-hearst-conform-finish/1- · [before](research/progress-images/baselines/a9f01188fb11d682f87f.jpg) / [after](research/progress-images/baselines/b7730a4d46d2ffbbac44.jpg)
- B277 · berkeley-hearst-conform-finish/comparison.jpg · [comparison](research/progress-images/baselines/4eb20b60987d3aa962d3.jpg)
- B278 · berkeley-hearst-conform-supported/0- · [before](research/progress-images/baselines/207e48708fcf224c7a7d.jpg) / [after](research/progress-images/baselines/8c0c3c3a3d6c9e1a6ee0.jpg)
- B279 · berkeley-hearst-conform-supported/1- · [before](research/progress-images/baselines/7fd0e0ca6260a56fa89b.jpg) / [after](research/progress-images/baselines/0c4ac47ead082240a7cf.jpg)
- B280 · berkeley-hearst-conform-supported/comparison.jpg · [comparison](research/progress-images/baselines/13345dddec9ef2c46082.jpg)
- B281 · berkeley-hearst-roof-preview/0- · [before](research/progress-images/baselines/06bdf6c925f1639cdeee.jpg) / [after](research/progress-images/baselines/5d77f61a366e0769ac58.jpg)
- B282 · berkeley-hearst-roof-preview/1- · [before](research/progress-images/baselines/e628f3ed61eaf9045076.jpg) / [after](research/progress-images/baselines/9533b0b74c37a5b77f2a.jpg)
- B283 · berkeley-hearst-roof-preview/comparison.jpg · [comparison](research/progress-images/baselines/78bc5195af458202856f.jpg)
- B284 · berkeley-hearst-terraces/0- · [before](research/progress-images/baselines/e1f9066981c161b95af6.jpg) / [after](research/progress-images/baselines/571c77b35ed6a1d0cb3c.jpg)
- B285 · berkeley-hearst-terraces/1- · [before](research/progress-images/baselines/fa28320bbf75ae60d6b1.jpg) / [after](research/progress-images/baselines/46cd744d889760472ec8.jpg)
- B286 · berkeley-hearst-terraces-closed/0- · [before](research/progress-images/baselines/c253545bb377bf92a643.jpg) / [after](research/progress-images/baselines/6dea83cef35b2ea91707.jpg)
- B287 · berkeley-hearst-terraces-closed/1- · [before](research/progress-images/baselines/6df19031132b2e935ef8.jpg) / [after](research/progress-images/baselines/b565330d7478c41a13c0.jpg)
- B288 · berkeley-hearst-terraces-closed/comparison.jpg · [comparison](research/progress-images/baselines/930604cf7e9c9dc7c8fc.jpg)

</details>

<details>
<summary>B289–B312 · saved experiment views</summary>

![Thumbnail index B289–B312](research/progress-images/plates/compare-013.jpg)

- B289 · berkeley-joined-landings/0- · [before](research/progress-images/baselines/d7af14864f0f90f2e928.jpg) / [after](research/progress-images/baselines/28ad9754fdbfbcf452d4.jpg)
- B290 · berkeley-joined-landings/1- · [before](research/progress-images/baselines/3045bd1f978ef98cc02b.jpg) / [after](research/progress-images/baselines/e6478a8d3f5f6e427d2b.jpg)
- B291 · berkeley-joined-landings/2- · [before](research/progress-images/baselines/c180fe359f8aeb5abb1f.jpg) / [after](research/progress-images/baselines/3a2f3b83269c3c1eb558.jpg)
- B292 · berkeley-joined-landings/landing-comparison.jpg · [comparison](research/progress-images/baselines/b7a352c2719d56ac44ec.jpg)
- B293 · berkeley-junction-r5/0- · [before](research/progress-images/baselines/03a3c4faa233f7f68712.jpg) / [after](research/progress-images/baselines/24a5634aed1c3a06fb74.jpg)
- B294 · berkeley-junction-r5/comparison.jpg · [comparison](research/progress-images/baselines/80b483d8e318dee208a5.jpg)
- B295 · berkeley-junction-r5-joined-overlap5/0- · [before](research/progress-images/baselines/e4f32f10855b28a8d7be.jpg) / [after](research/progress-images/baselines/d98f47cd9537d54ca3b3.jpg)
- B296 · berkeley-junction-r5-joined-overlap5/comparison.jpg · [comparison](research/progress-images/baselines/eb430164bdb958692154.jpg)
- B297 · berkeley-junction-transfer/w235820796/after/0- · [before](research/progress-images/baselines/865e98747a051c8c99cd.jpg) / [after](research/progress-images/baselines/b85c10a720cc01b5b21f.jpg)
- B298 · berkeley-junction-transfer/w235820796/after/comparison.jpg · [comparison](research/progress-images/baselines/baa90c1c39347b44619a.jpg)
- B299 · berkeley-low-relief-paving/0- · [before](research/progress-images/baselines/8cdaa6289f4c8592cf62.jpg) / [after](research/progress-images/baselines/bb6d9dc7f0fd3facc8fd.jpg)
- B300 · berkeley-low-relief-paving/comparison.jpg · [comparison](research/progress-images/baselines/4e9d031a485f6e2e7645.jpg)
- B301 · berkeley-masonry-columns/0- · [before](research/progress-images/baselines/6ee9542c5906d1584b27.jpg) / [after](research/progress-images/baselines/86b8616bd6d8bca6214d.jpg)
- B302 · berkeley-measured-wall-setbacks/0- · [before](research/progress-images/baselines/78f3f2b476bc3dfa4740.jpg) / [after](research/progress-images/baselines/03ec19fcbdb2e2f968f8.jpg)
- B303 · berkeley-measured-wall-setbacks/1- · [before](research/progress-images/baselines/e5b25d02863febf287a9.jpg) / [after](research/progress-images/baselines/f031e312610c58f8f7e5.jpg)
- B304 · berkeley-measured-wall-setbacks/comparison.jpg · [comparison](research/progress-images/baselines/5d7a76fe957da7e32e92.jpg)
- B305 · berkeley-open-shelters/0- · [before](research/progress-images/baselines/adc05636090e1e7d3465.jpg) / [after](research/progress-images/baselines/fbf1437c42a2300e1eed.jpg)
- B306 · berkeley-open-shelters/comparison.jpg · [comparison](research/progress-images/baselines/e751c35bdd5584b5b9d5.jpg)
- B307 · berkeley-passage-links/0- · [before](research/progress-images/baselines/e3d66e22325a1416983f.jpg) / [after](research/progress-images/baselines/c4e0e5b05e74083829fe.jpg)
- B308 · berkeley-passages/0- · [before](research/progress-images/baselines/bbde6ee2aa53c2d5a57c.jpg) / [after](research/progress-images/baselines/352142e0541c7d588033.jpg)
- B309 · berkeley-passages/1- · [before](research/progress-images/baselines/ca64196118338eb5aa84.jpg) / [after](research/progress-images/baselines/d5aa1f0cbad6dcd4448c.jpg)
- B310 · berkeley-passages/2- · [before](research/progress-images/baselines/833c0437aabf063d5154.jpg) / [after](research/progress-images/baselines/9ec6874097c54bb20562.jpg)
- B311 · berkeley-passages/3- · [before](research/progress-images/baselines/8df185ab1488d891f7b7.jpg) / [after](research/progress-images/baselines/e64f06b33f86cd84363b.jpg)
- B312 · berkeley-rack-connect-nearest/0- · [before](research/progress-images/baselines/43e1272ae758d1325d0b.jpg) / [after](research/progress-images/baselines/9015f059e54e19dd15f8.jpg)

</details>

<details>
<summary>B313–B336 · saved experiment views</summary>

![Thumbnail index B313–B336](research/progress-images/plates/compare-014.jpg)

- B313 · berkeley-rack-connect-nearest/comparison.jpg · [comparison](research/progress-images/baselines/f436110240f98783be36.jpg)
- B314 · berkeley-rack-surfaces/0- · [before](research/progress-images/baselines/1f8358c6fa532cf3adca.jpg) / [after](research/progress-images/baselines/db78fce1e9b672514f99.jpg)
- B315 · berkeley-rack-surfaces/comparison.jpg · [comparison](research/progress-images/baselines/44693f9391189d05e74a.jpg)
- B316 · berkeley-radial-exact-tiles/0- · [before](research/progress-images/baselines/6747be743d26ce379d1a.jpg) / [after](research/progress-images/baselines/bf5a2e3d89f3a087f229.jpg)
- B317 · berkeley-radial-exact-tiles/1- · [before](research/progress-images/baselines/ea8b99f94a7935f48007.jpg) / [after](research/progress-images/baselines/5b440184287e7d2aceb4.jpg)
- B318 · berkeley-radial-exact-tiles/comparison.jpg · [comparison](research/progress-images/baselines/965a47e39e949d3c3c51.jpg)
- B319 · berkeley-radial-seating/0- · [before](research/progress-images/baselines/01d83a597efe7b14712f.jpg) / [after](research/progress-images/baselines/ba7f793083ac069ac243.jpg)
- B320 · berkeley-radial-seating/1- · [before](research/progress-images/baselines/f021b56ed5694f325eed.jpg) / [after](research/progress-images/baselines/28afbe2695bdc9f961f5.jpg)
- B321 · berkeley-radial-tiles/0- · [before](research/progress-images/baselines/7b90b2900176b9ddc4e6.jpg) / [after](research/progress-images/baselines/9584a11cc87ee8042ccf.jpg)
- B322 · berkeley-radial-tiles/1- · [before](research/progress-images/baselines/f89b27c19eeccfa36c88.jpg) / [after](research/progress-images/baselines/75bed9154e3ee54e2c0b.jpg)
- B323 · berkeley-radial-tiles/comparison.jpg · [comparison](research/progress-images/baselines/cb1f83768483f72d2669.jpg)
- B324 · berkeley-ring-continuous-tiles/0- · [before](research/progress-images/baselines/0442bb647cecb062828d.jpg) / [after](research/progress-images/baselines/143d697794ee1c63f45a.jpg)
- B325 · berkeley-ring-continuous-tiles/1- · [before](research/progress-images/baselines/275c3cb536590d64ad6f.jpg) / [after](research/progress-images/baselines/5daed75804b1af9f23c9.jpg)
- B326 · berkeley-ring-continuous-tiles/2- · [before](research/progress-images/baselines/34925a3db0ef7ed47b82.jpg) / [after](research/progress-images/baselines/c0f679acdee0b66799cc.jpg)
- B327 · berkeley-ring-continuous-tiles/comparison.jpg · [comparison](research/progress-images/baselines/b2802afc41116660eb92.jpg)
- B328 · berkeley-ring-grid-tiles/0- · [before](research/progress-images/baselines/a02755bcc1a36a4e1265.jpg) / [after](research/progress-images/baselines/c6d2401644918ec018e5.jpg)
- B329 · berkeley-ring-grid-tiles/1- · [before](research/progress-images/baselines/41a0bc0bab6320a7a532.jpg) / [after](research/progress-images/baselines/a0b545891ff11855d8c0.jpg)
- B330 · berkeley-ring-grid-tiles/2- · [before](research/progress-images/baselines/05c107a9dca1556f7bdb.jpg) / [after](research/progress-images/baselines/7d06e7047282e6cf6d37.jpg)
- B331 · berkeley-roof-creases/0- · [before](research/progress-images/baselines/3ca7dc5e97261a7ddc07.jpg) / [after](research/progress-images/baselines/651dc53b8a588f067cf4.jpg)
- B332 · berkeley-roof-height-half/0- · [before](research/progress-images/baselines/ae9dbdbde8a77757c790.jpg) / [after](research/progress-images/baselines/b6c625dde0582f2fe7ee.jpg)
- B333 · berkeley-roof-strip-audit/0- · [before](research/progress-images/baselines/c544f98b3b6c308313bf.jpg) / [after](research/progress-images/baselines/36fcf2cedb51db7c1594.jpg)
- B334 · berkeley-roof-strip-audit/1- · [before](research/progress-images/baselines/b3e9b4c6cac333febd95.jpg) / [after](research/progress-images/baselines/869eb7e4e5de9f8f33f5.jpg)
- B335 · berkeley-rooftop-pool-regeneration/0- · [before](research/progress-images/baselines/484f56ff1b4e3b1a9ddc.jpg) / [after](research/progress-images/baselines/58590bb883a35de6239e.jpg)
- B336 · berkeley-rooftop-pool-regeneration/1- · [before](research/progress-images/baselines/a416b19c3c6b0ef4cdcd.jpg) / [after](research/progress-images/baselines/d33913a4d8e279d68f75.jpg)

</details>

<details>
<summary>B337–B360 · saved experiment views</summary>

![Thumbnail index B337–B360](research/progress-images/plates/compare-015.jpg)

- B337 · berkeley-seating-confined/0- · [before](research/progress-images/baselines/09b5144f05d4a6f23fdf.jpg) / [after](research/progress-images/baselines/958e3596aa3b3d48c5ec.jpg)
- B338 · berkeley-seating-confined/1- · [before](research/progress-images/baselines/5d5f4803b36f7c6eed81.jpg) / [after](research/progress-images/baselines/54f534cd13c4ba589203.jpg)
- B339 · berkeley-seating-confined/comparison.jpg · [comparison](research/progress-images/baselines/3a11a6231353ab9953cb.jpg)
- B340 · berkeley-seating-subgrade/0- · [before](research/progress-images/baselines/affeeaed6457e202e92a.jpg) / [after](research/progress-images/baselines/143d173fdaf9f3ce6326.jpg)
- B341 · berkeley-seating-subgrade/1- · [before](research/progress-images/baselines/20fa438dd3aa85f630f5.jpg) / [after](research/progress-images/baselines/9de256bebb3151881136.jpg)
- B342 · berkeley-seating-subgrade/comparison.jpg · [comparison](research/progress-images/baselines/84e623f246d6f4d2308f.jpg)
- B343 · berkeley-service-junctions/0- · [before](research/progress-images/baselines/1963bb2c5ff849c296f5.jpg) / [after](research/progress-images/baselines/120bf27d84e7c85c7928.jpg)
- B344 · berkeley-service-junctions/1- · [before](research/progress-images/baselines/583f48c84f5eab9ab1e7.jpg) / [after](research/progress-images/baselines/a200c9f8ebc99ff1bbb6.jpg)
- B345 · berkeley-service-low-paving/0- · [before](research/progress-images/baselines/1fd2211ddab454e1dd1b.jpg) / [after](research/progress-images/baselines/390ce24d6bd293f76d10.jpg)
- B346 · berkeley-service-low-paving/1- · [before](research/progress-images/baselines/ccb64ebae6e90e074b54.jpg) / [after](research/progress-images/baselines/a3a1cb838c5fe6e24690.jpg)
- B347 · berkeley-sidewalk-gap0.0/0- · [before](research/progress-images/baselines/53bc071a6f5ca3d3160d.jpg) / [after](research/progress-images/baselines/8febfd786cb1b3728917.jpg)
- B348 · berkeley-sidewalk-gap0.0/comparison.jpg · [comparison](research/progress-images/baselines/34688cfd1a7cd02a3811.jpg)
- B349 · berkeley-sidewalk-gaplocal/0- · [before](research/progress-images/baselines/5295d24fd219bff417ba.jpg) / [after](research/progress-images/baselines/ccb04578313328be2f62.jpg)
- B350 · berkeley-static-world/0- · [before](research/progress-images/baselines/659a41b3141f153ce359.jpg) / [after](research/progress-images/baselines/fb11a5aec8b322080838.jpg)
- B351 · berkeley-static-world/1- · [before](research/progress-images/baselines/5fc4e7adcb8b0d966c3e.jpg) / [after](research/progress-images/baselines/175b1ae443fddde60f0b.jpg)
- B352 · berkeley-static-world/comparison.jpg · [comparison](research/progress-images/baselines/8a7996faec053ceef41b.jpg)
- B353 · berkeley-storey-learned/0- · [before](research/progress-images/baselines/178ff2c1c44f5b6e5f66.jpg) / [after](research/progress-images/baselines/ea78c7e930b11f1a4bd3.jpg)
- B354 · berkeley-storey-learned/comparison.jpg · [comparison](research/progress-images/baselines/398d827231a29616c07d.jpg)
- B355 · berkeley-street-evidence/cesar-chavez-door-clay-comparison.jpg · [comparison](research/progress-images/baselines/80dd0564b1b32616b6bb.jpg)
- B356 · berkeley-strip-expanded/0- · [before](research/progress-images/baselines/85ce835571e3931ec7c5.jpg) / [after](research/progress-images/baselines/e143086fb1239ada6557.jpg)
- B357 · berkeley-strip-expanded/1- · [before](research/progress-images/baselines/4fcecdda0d1a1f024211.jpg) / [after](research/progress-images/baselines/405c90f86c65f6cffd12.jpg)
- B358 · berkeley-strip-transfer/0- · [before](research/progress-images/baselines/ed1594845a6c1602483a.jpg) / [after](research/progress-images/baselines/4cdf1311f1e7a598b9fd.jpg)
- B359 · berkeley-strip-transfer/1- · [before](research/progress-images/baselines/45474a21ca788dede482.jpg) / [after](research/progress-images/baselines/c789debb8680757da324.jpg)
- B360 · berkeley-strip-transfer/2- · [before](research/progress-images/baselines/3606954e579cdc20d9bd.jpg) / [after](research/progress-images/baselines/5cbe689a7ff40541e30a.jpg)

</details>

<details>
<summary>B361–B384 · saved experiment views</summary>

![Thumbnail index B361–B384](research/progress-images/plates/compare-016.jpg)

- B361 · berkeley-supported-sills/0- · [before](research/progress-images/baselines/3a7cf815b2842186a465.jpg) / [after](research/progress-images/baselines/67f18bcd8a4ec284b82a.jpg)
- B362 · berkeley-supported-sills/comparison.jpg · [comparison](research/progress-images/baselines/a126e1d18e70e183893b.jpg)
- B363 · berkeley-surveyed-columns/0- · [before](research/progress-images/baselines/407d947667607cc8584f.jpg) / [after](research/progress-images/baselines/a42dbf31de4cae949e67.jpg)
- B364 · berkeley-surveyed-columns/comparison.jpg · [comparison](research/progress-images/baselines/68a14a1f67a748a31b8f.jpg)
- B365 · berkeley-tactile-pilot/after/0- · [before](research/progress-images/baselines/fa2bc73a874822cfeace.jpg) / [after](research/progress-images/baselines/ea502a0f62b1f16aa956.jpg)
- B366 · berkeley-tactile-pilot/after/comparison.jpg · [comparison](research/progress-images/baselines/774824061f0317349b3c.jpg)
- B367 · berkeley-tactile-segments/after/0- · [before](research/progress-images/baselines/1d1454b8874e79b7931b.jpg) / [after](research/progress-images/baselines/0765273b2d2a40c1d163.jpg)
- B368 · berkeley-terrain-fit-stairs/0- · [before](research/progress-images/baselines/fa25581c5ff10b7e665c.jpg) / [after](research/progress-images/baselines/025e2389b38188505629.jpg)
- B369 · berkeley-terrain-fit-stairs/stair-comparison.jpg · [comparison](research/progress-images/baselines/2ee34bb4df16c9d482b7.jpg)
- B370 · berkeley-terrain-fit-stairs-cut/0- · [before](research/progress-images/baselines/1e39ec9a77b6ab380372.jpg) / [after](research/progress-images/baselines/9bca733704d8cfa4969d.jpg)
- B371 · berkeley-terrain-fit-stairs-cut-gated/0- · [before](research/progress-images/baselines/d5a5b10b9b9d1ca9bdb7.jpg) / [after](research/progress-images/baselines/20ad54135a56c9e4e73b.jpg)
- B372 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass/0- · [before](research/progress-images/baselines/416d44b7202abbdab0b9.jpg) / [after](research/progress-images/baselines/cdcfc3433a5c601f7598.jpg)
- B373 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass/comparison.jpg · [comparison](research/progress-images/baselines/8fbe6dbb7325d21874a2.jpg)
- B374 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-distributed/0- · [before](research/progress-images/baselines/86a1fb39c2f19d432fc2.jpg) / [after](research/progress-images/baselines/f449665f4b001ed670b5.jpg)
- B375 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-distributed-crossfall0.08/0- · [before](research/progress-images/baselines/acb28d0a599ab8901c1e.jpg) / [after](research/progress-images/baselines/9334ef16354dd1de4410.jpg)
- B376 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-distributed-dsm-dem1-post3.584/0- · [before](research/progress-images/baselines/251939a392d944669a46.jpg) / [after](research/progress-images/baselines/dc14736960759c6a553a.jpg)
- B377 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-distributed-dsm-dem1-post3.584/1- · [before](research/progress-images/baselines/605ed58054baa32e82c3.jpg) / [after](research/progress-images/baselines/eb0f594ba8bcd9a91e40.jpg)
- B378 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-distributed-dsm-dem1-post3.584/comparison.jpg · [comparison](research/progress-images/baselines/d050ae55ef9074420b0c.jpg)
- B379 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-distributed-groundcount0.9/0- · [before](research/progress-images/baselines/ceba2b3f8a64eec6a34f.jpg) / [after](research/progress-images/baselines/4f2547f27fc4927d181a.jpg)
- B380 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-distributed-groundcount0.9/comparison.jpg · [comparison](research/progress-images/baselines/15d6175cf3338929b218.jpg)
- B381 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584/0- · [before](research/progress-images/baselines/36eb08c8932515878d8b.jpg) / [after](research/progress-images/baselines/583541fc4e89bd4b5924.jpg)
- B382 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584/comparison.jpg · [comparison](research/progress-images/baselines/73521c2f671b9fcd15fe.jpg)
- B383 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights/0- · [before](research/progress-images/baselines/98ed958a4cc4961a15a5.jpg) / [after](research/progress-images/baselines/d8e30826556e6932e36e.jpg)
- B384 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights/comparison.jpg · [comparison](research/progress-images/baselines/81357c9183bf64849eea.jpg)

</details>

<details>
<summary>B385–B408 · saved experiment views</summary>

![Thumbnail index B385–B408](research/progress-images/plates/compare-017.jpg)

- B385 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask/0- · [before](research/progress-images/baselines/53008768f1e729c45285.jpg) / [after](research/progress-images/baselines/55f05cde02d6419dff0f.jpg)
- B386 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask/comparison.jpg · [comparison](research/progress-images/baselines/9a7e1781669ef1dd1e21.jpg)
- B387 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-localroofs/0- · [before](research/progress-images/baselines/6d0f30fa12bbf6485ed0.jpg) / [after](research/progress-images/baselines/19e0eafa09451e544172.jpg)
- B388 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-localroofs/1- · [before](research/progress-images/baselines/223f1991a9fbeb443f13.jpg) / [after](research/progress-images/baselines/69d210b6bda567b1bc03.jpg)
- B389 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-localroofs/senior-hall/0- · [before](research/progress-images/baselines/fbeab7341fb4d79ba360.jpg) / [after](research/progress-images/baselines/b74f8f9186cce4b4674f.jpg)
- B390 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-localroofs/senior-hall/1- · [before](research/progress-images/baselines/412b0acdec238f7cb5a5.jpg) / [after](research/progress-images/baselines/86e46397a6e6f86c780e.jpg)
- B391 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-localroofs/senior-hall/comparison.jpg · [comparison](research/progress-images/baselines/10eb5de09dee590e686f.jpg)
- B392 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes/0- · [before](research/progress-images/baselines/789fd8e6260bcb72af1d.jpg) / [after](research/progress-images/baselines/bcb3f4341b83dbe408b9.jpg)
- B393 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes/1- · [before](research/progress-images/baselines/326f5d59045216c4ff19.jpg) / [after](research/progress-images/baselines/0651b24d5f6532d93308.jpg)
- B394 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes/comparison.jpg · [comparison](research/progress-images/baselines/cf1f68dc9347cfd0659f.jpg)
- B395 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve/0- · [before](research/progress-images/baselines/91d0f58ba115b673ce7b.jpg) / [after](research/progress-images/baselines/f37164df2589f43f88bc.jpg)
- B396 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve/1- · [before](research/progress-images/baselines/da2af1dbdd230b0a93f1.jpg) / [after](research/progress-images/baselines/e1112222166ecc0cdea4.jpg)
- B397 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve/comparison.jpg · [comparison](research/progress-images/baselines/236508ba0e2b2521a1f9.jpg)
- B398 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-balanced-guard-batch-trim-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/2e63ecc336a13446d0ed.jpg) / [after](research/progress-images/baselines/702608818779a25925ac.jpg)
- B399 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-balanced-guard-batch-trim-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/bae02110c7e82d3e1f8d.jpg) / [after](research/progress-images/baselines/9a9aa321eda8f0e7eea4.jpg)
- B400 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-batch-trim-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/ae39d8f1119dc2253201.jpg) / [after](research/progress-images/baselines/e3da1b7557f7632c4b6b.jpg)
- B401 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-batch-trim-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/83617e2b9c6542792eaa.jpg) / [after](research/progress-images/baselines/0eb3dc4ae877b9de670f.jpg)
- B402 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-cutbase-groundedtreads-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/9301460d536b0bf5359f.jpg) / [after](research/progress-images/baselines/cc71c8c96f7b2914524b.jpg)
- B403 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-cutbase-groundedtreads-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/7753187cc4486ce9348e.jpg) / [after](research/progress-images/baselines/52ce0ae92b9d6c30026a.jpg)
- B404 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/666fa8d0807236584107.jpg) / [after](research/progress-images/baselines/75d7fc589de30e241e66.jpg)
- B405 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/64f0306f6b8bc7cd883a.jpg) / [after](research/progress-images/baselines/e35bbb287f73abe64874.jpg)
- B406 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-fillgaps/0- · [before](research/progress-images/baselines/32e91cdb3c2d6868aa00.jpg) / [after](research/progress-images/baselines/be35ce1d8cc9deacd3f3.jpg)
- B407 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-fillgaps/1- · [before](research/progress-images/baselines/e9e6b4554c113a9731ec.jpg) / [after](research/progress-images/baselines/d8a2693d88ebd235bcae.jpg)
- B408 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-groundedtreads-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/43dce8e8d636515c069f.jpg) / [after](research/progress-images/baselines/3fbd615aeb7ea7dca798.jpg)

</details>

<details>
<summary>B409–B432 · saved experiment views</summary>

![Thumbnail index B409–B432](research/progress-images/plates/compare-018.jpg)

- B409 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-groundedtreads-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/5da5686bee141a4307dd.jpg) / [after](research/progress-images/baselines/c4b9efa6296e50773b41.jpg)
- B410 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-groundedtreads-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/comparison.jpg · [comparison](research/progress-images/baselines/6072de4c2836a140bad9.jpg)
- B411 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-guard-batch-trim-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/0e04e0309cc1ce174f4b.jpg) / [after](research/progress-images/baselines/2222b8f7ad3ded600a21.jpg)
- B412 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-guard-batch-trim-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/2c733de0537789f66c1b.jpg) / [after](research/progress-images/baselines/12f48b97d1867fe23085.jpg)
- B413 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-guard-batch-trim-endfit-shortflight-risk/comparison.jpg · [comparison](research/progress-images/baselines/48166d665fba43968405.jpg)
- B414 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-joined-shortflight-risk/0- · [before](research/progress-images/baselines/c585c06ba85b0a638f1a.jpg) / [after](research/progress-images/baselines/ace5483316eed55fab6a.jpg)
- B415 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-joined-shortflight-risk/1- · [before](research/progress-images/baselines/2fa8edb1fd2b1f522988.jpg) / [after](research/progress-images/baselines/b9b28af0534bb4e3880e.jpg)
- B416 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-junctions-cutbase-groundedtreads-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/d379fd660b609b38c28e.jpg) / [after](research/progress-images/baselines/2384f940edf90475ded5.jpg)
- B417 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-junctions-cutbase-groundedtreads-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/d514be4600a8b801012a.jpg) / [after](research/progress-images/baselines/72834ff0297652d3b227.jpg)
- B418 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-junctions-cutbase-groundedtreads-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/comparison.jpg · [comparison](research/progress-images/baselines/73a3e33f6ee387dbf084.jpg)
- B419 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-risk/0- · [before](research/progress-images/baselines/3316d8ea4c2a51c90e36.jpg) / [after](research/progress-images/baselines/2a2b2259b0683c7bf32d.jpg)
- B420 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-risk/1- · [before](research/progress-images/baselines/56e1c753ec154212d664.jpg) / [after](research/progress-images/baselines/b931e4be5459b17c2284.jpg)
- B421 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-screened/0- · [before](research/progress-images/baselines/bb395bfee9a5418ef14d.jpg) / [after](research/progress-images/baselines/27a4fbb7f94fe928552c.jpg)
- B422 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-screened/1- · [before](research/progress-images/baselines/977ede32b98bb66f4c56.jpg) / [after](research/progress-images/baselines/bcda955df0aca314a252.jpg)
- B423 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/748f197efd63cca8428d.jpg) / [after](research/progress-images/baselines/570e511737b798a7c1ee.jpg)
- B424 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-seamguard-balanced-guard-batch-trim-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/716bdd69ecf793f35b61.jpg) / [after](research/progress-images/baselines/d72c8591a5bab1e33ce7.jpg)
- B425 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-shortflight-risk/0- · [before](research/progress-images/baselines/4f69e744ef0b0f617e06.jpg) / [after](research/progress-images/baselines/4fdb27e90da11505d868.jpg)
- B426 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-shortflight-risk/1- · [before](research/progress-images/baselines/f79e8b1132bde261b6f3.jpg) / [after](research/progress-images/baselines/48ef6ede0e15c7ddefee.jpg)
- B427 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-shortflight-risk/comparison.jpg · [comparison](research/progress-images/baselines/cf798bf4c03394629a9f.jpg)
- B428 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-trim-endfit-shortflight-risk/0- · [before](research/progress-images/baselines/bedf131c74eeac0a07f7.jpg) / [after](research/progress-images/baselines/cf7dcfc59b7f7caa6ad8.jpg)
- B429 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-campus-preserve-trim-endfit-shortflight-risk/1- · [before](research/progress-images/baselines/83c33812bf16d2313669.jpg) / [after](research/progress-images/baselines/dac58b29ba5a26231f16.jpg)
- B430 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-transfer/0- · [before](research/progress-images/baselines/330248aa99faf8806dce.jpg) / [after](research/progress-images/baselines/bb4cd6d74a053eb20641.jpg)
- B431 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-transfer/1- · [before](research/progress-images/baselines/8e9b477abab6e0a33ca6.jpg) / [after](research/progress-images/baselines/cfb2a7bc42576b64eb6b.jpg)
- B432 · berkeley-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584-skylights-hostmask-returnplanes-transfer/comparison.jpg · [comparison](research/progress-images/baselines/27b92daf78efc5542f0f.jpg)

</details>

<details>
<summary>B433–B456 · saved experiment views</summary>

![Thumbnail index B433–B456](research/progress-images/plates/compare-019.jpg)

- B433 · berkeley-terrain-fit-stairs-cut-gated-shared-grass/0- · [before](research/progress-images/baselines/dcae550ea9c651cec912.jpg) / [after](research/progress-images/baselines/55f9ebc0d17845972717.jpg)
- B434 · berkeley-terrain-fit-stairs-edges/0- · [before](research/progress-images/baselines/5dd8dc19f632848678c4.jpg) / [after](research/progress-images/baselines/c53f5f1bbd58d93bc458.jpg)
- B435 · berkeley-three-landings/0- · [before](research/progress-images/baselines/6975b4c891f7a3cf0c0d.jpg) / [after](research/progress-images/baselines/3d2a8bd6f2729764921f.jpg)
- B436 · berkeley-three-landings/1- · [before](research/progress-images/baselines/67d491eee68322319aac.jpg) / [after](research/progress-images/baselines/96be0008874fb20974bb.jpg)
- B437 · berkeley-three-landings/2- · [before](research/progress-images/baselines/db420bcb97094210457d.jpg) / [after](research/progress-images/baselines/7eec7de096005a90107a.jpg)
- B438 · berkeley-walking-detail-p02/0- · [before](research/progress-images/baselines/78f4d849a56cacb7e10c.jpg) / [after](research/progress-images/baselines/78b1ab0a8c28653c7c75.jpg)
- B439 · berkeley-walking-detail-p02/1- · [before](research/progress-images/baselines/65528a79fb1342923d4c.jpg) / [after](research/progress-images/baselines/d8e12d81700124763365.jpg)
- B440 · berkeley-walking-detail-p02/2- · [before](research/progress-images/baselines/6e6f2b48ca65394f4a18.jpg) / [after](research/progress-images/baselines/9b6e689e23f8eb6774c3.jpg)
- B441 · berkeley-walking-detail-p03/0- · [before](research/progress-images/baselines/59646652a20f07fffee8.jpg) / [after](research/progress-images/baselines/07b6ce0d6dc704942805.jpg)
- B442 · berkeley-walking-detail-p03/1- · [before](research/progress-images/baselines/fddf2b9dfbea3da31269.jpg) / [after](research/progress-images/baselines/6b5bd27699b9ef041890.jpg)
- B443 · berkeley-walking-detail-p03/2- · [before](research/progress-images/baselines/445e38ea22eace0dfd14.jpg) / [after](research/progress-images/baselines/e16a80ece935cff213bd.jpg)
- B444 · berkeley-walking-detail-p03/comparison.png · [comparison](research/progress-images/baselines/6bfd431a5a78960cd97f.jpg)
- B445 · berkeley-walking-measured/0- · [before](research/progress-images/baselines/95291358981e59193b8c.jpg) / [after](research/progress-images/baselines/b85974076e7b949b2694.jpg)
- B446 · berkeley-walking-measured/1- · [before](research/progress-images/baselines/9f3b566baa46a38ca181.jpg) / [after](research/progress-images/baselines/7cca51ad73c0bcf8e7b8.jpg)
- B447 · berkeley-walking-measured/walking-comparison.jpg · [comparison](research/progress-images/baselines/09c9d7b9cd08d247122b.jpg)
- B448 · berkeley-waste-baskets-seated/0- · [before](research/progress-images/baselines/f5267dcd5e8fa682b4b8.jpg) / [after](research/progress-images/baselines/dc5ff395fadbf4f8a8ed.jpg)
- B449 · berkeley-waste-baskets-seated/comparison.jpg · [comparison](research/progress-images/baselines/cb4251e88e49e262c01d.jpg)
- B450 · berkeley-window-row-preview/0- · [before](research/progress-images/baselines/144bf6982c91401a1def.jpg) / [after](research/progress-images/baselines/b62b3c5d9d928bd34b32.jpg)
- B451 · berkeley-window-row-preview/comparison.jpg · [comparison](research/progress-images/baselines/c87ecdc5c35f2c69cdec.jpg)
- B452 · cambridge-bike-stands/0- · [before](research/progress-images/baselines/ed01e77369842dd14ea8.jpg) / [after](research/progress-images/baselines/18b4b85116476ea3801d.jpg)
- B453 · cambridge-passage-entrances/0- · [before](research/progress-images/baselines/436e0467b77b000661b8.jpg) / [after](research/progress-images/baselines/5432cc5dc6bce2b3d086.jpg)
- B454 · cambridge-passage-trial/0- · [before](research/progress-images/baselines/68636eb0847d8194af6c.jpg) / [after](research/progress-images/baselines/d7585b4491fe48ec6230.jpg)
- B455 · cambridge-passage-trial/1- · [before](research/progress-images/baselines/01bce37f518f83b90de8.jpg) / [after](research/progress-images/baselines/a03683eec3e80afa2217.jpg)
- B456 · cambridge-passage-turns/0- · [before](research/progress-images/baselines/9805d8f3ddd261ad9208.jpg) / [after](research/progress-images/baselines/393a41ec52e6a4f17168.jpg)

</details>

<details>
<summary>B457–B480 · saved experiment views</summary>

![Thumbnail index B457–B480](research/progress-images/plates/compare-020.jpg)

- B457 · cambridge-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584/0- · [before](research/progress-images/baselines/e758e1f5e74bd896aa94.jpg) / [after](research/progress-images/baselines/7ce16ef2cc11bf13aa82.jpg)
- B458 · cambridge-terrain-fit-stairs-cut-gated-shared-full-grass-entries-distributed-dsm-dem1-post3.584/comparison.jpg · [comparison](research/progress-images/baselines/e89174a1175628a32ce2.jpg)
- B459 · campus-allston-anchored/0- · [before](research/progress-images/baselines/36861eb009684f003e87.jpg) / [after](research/progress-images/baselines/b0621f46a9383067565b.jpg)
- B460 · campus-allston-anchored/1- · [before](research/progress-images/baselines/0d8286d2e5a4f78dd567.jpg) / [after](research/progress-images/baselines/558d36e26e9b5609f89b.jpg)
- B461 · campus-allston-anchored/2- · [before](research/progress-images/baselines/88cb55ae20701c8e543f.jpg) / [after](research/progress-images/baselines/abaf6b77f69a8c72c2e1.jpg)
- B462 · campus-allston-anchored/comparison.jpg · [comparison](research/progress-images/baselines/3e71000c81be7389a834.jpg)
- B463 · campus-allston-linked/0- · [before](research/progress-images/baselines/5a086a3a4fbb58af570b.jpg) / [after](research/progress-images/baselines/9681d485c9d0f85a668d.jpg)
- B464 · campus-allston-linked/1- · [before](research/progress-images/baselines/6202b240b6efda81a096.jpg) / [after](research/progress-images/baselines/d6bc47eded1b73bffe4c.jpg)
- B465 · campus-allston-linked/2- · [before](research/progress-images/baselines/cfd6bc47d3288e4b2a3c.jpg) / [after](research/progress-images/baselines/8349f332243d2f35080a.jpg)
- B466 · campus-allston-linked/comparison.jpg · [comparison](research/progress-images/baselines/818ece76deb15c227a1b.jpg)
- B467 · campus-anchor-auto-pairs/0- · [before](research/progress-images/baselines/45ee50ad6756e5dba8dc.jpg) / [after](research/progress-images/baselines/71b1c398c07e8e725104.jpg)
- B468 · campus-anchor-auto-pairs/1- · [before](research/progress-images/baselines/fe77929945d818222d4a.jpg) / [after](research/progress-images/baselines/47ad9445bbc37f9e87fb.jpg)
- B469 · campus-anchor-auto-pairs/comparison.jpg · [comparison](research/progress-images/baselines/7b117904623b3ebd67cd.jpg)
- B470 · campus-anchor-crossbars/0- · [before](research/progress-images/baselines/0a1909a89ea4a7a156fb.jpg) / [after](research/progress-images/baselines/d7f22adcc9d0d97d23b8.jpg)
- B471 · campus-anchor-crossbars/1- · [before](research/progress-images/baselines/c6009f53ab4b6da94029.jpg) / [after](research/progress-images/baselines/e7a6631cdad1d3d5c6ed.jpg)
- B472 · campus-anchor-crossbars/comparison.jpg · [comparison](research/progress-images/baselines/f7deb198c95e77fa145a.jpg)
- B473 · campus-anchor-elevations/0- · [before](research/progress-images/baselines/db60c45a2157bcc60fe9.jpg) / [after](research/progress-images/baselines/296a98c4ba9619762583.jpg)
- B474 · campus-anchor-elevations/1- · [before](research/progress-images/baselines/8d697935126f4ae26161.jpg) / [after](research/progress-images/baselines/b74af2a0d9527bf619ca.jpg)
- B475 · campus-anchor-elevations/comparison.jpg · [comparison](research/progress-images/baselines/c5d036117dbd2fcf7c1e.jpg)
- B476 · campus-anchor-mullions/0- · [before](research/progress-images/baselines/7da937e7f8e67b399471.jpg) / [after](research/progress-images/baselines/e189d2d24df61ca83d71.jpg)
- B477 · campus-anchor-mullions/1- · [before](research/progress-images/baselines/55e120415138c1d620d2.jpg) / [after](research/progress-images/baselines/88e524c0563bfcfebe29.jpg)
- B478 · campus-anchor-pane-edges/0- · [before](research/progress-images/baselines/22ee507def8db5ec30ea.jpg) / [after](research/progress-images/baselines/67251391f8592fe9e46b.jpg)
- B479 · campus-anchor-pane-edges/1- · [before](research/progress-images/baselines/14d40692922b61614589.jpg) / [after](research/progress-images/baselines/6534dee9104b4e275116.jpg)
- B480 · campus-anchor-pane-edges/comparison.jpg · [comparison](research/progress-images/baselines/e4162cc817130f890187.jpg)

</details>

<details>
<summary>B481–B504 · saved experiment views</summary>

![Thumbnail index B481–B504](research/progress-images/plates/compare-021.jpg)

- B481 · campus-anchor-recessed/0- · [before](research/progress-images/baselines/e2608aeddc36466cf8ad.jpg) / [after](research/progress-images/baselines/b0af3a49e40cbc483956.jpg)
- B482 · campus-anchor-recessed/1- · [before](research/progress-images/baselines/57e643e2893ad399710b.jpg) / [after](research/progress-images/baselines/5cbe38da363e210854e5.jpg)
- B483 · campus-anchor-recessed/comparison.jpg · [comparison](research/progress-images/baselines/194080081984a2420a33.jpg)
- B484 · campus-art-bay-panels/0- · [before](research/progress-images/baselines/2482c1aa164da5bf172e.jpg) / [after](research/progress-images/baselines/e93ff6004d466e787086.jpg)
- B485 · campus-art-bay-panels/1- · [before](research/progress-images/baselines/8fe7cceaeb683cf1f79a.jpg) / [after](research/progress-images/baselines/f5879a44d3d0ddc94e5f.jpg)
- B486 · campus-art-bay-panels/2- · [before](research/progress-images/baselines/6457023438e7dba93370.jpg) / [after](research/progress-images/baselines/4ae191c5874a9df78e58.jpg)
- B487 · campus-art-bay-panels/comparison.jpg · [comparison](research/progress-images/baselines/300436dc9b537398e584.jpg)
- B488 · campus-art-bay-pooled/0- · [before](research/progress-images/baselines/041a64c6ead30745aa13.jpg) / [after](research/progress-images/baselines/06a4897284e49ca6c83c.jpg)
- B489 · campus-art-bay-pooled/1- · [before](research/progress-images/baselines/8c6836b6c0ff64b931b1.jpg) / [after](research/progress-images/baselines/c092c0e627c0153a7d3f.jpg)
- B490 · campus-art-bay-pooled/2- · [before](research/progress-images/baselines/fc7ed75d193b27ee46cf.jpg) / [after](research/progress-images/baselines/de05ef12aabc6b6dd35b.jpg)
- B491 · campus-art-bay-windows/0- · [before](research/progress-images/baselines/226c422c00dba77432be.jpg) / [after](research/progress-images/baselines/3b84aeca5ffa074a4453.jpg)
- B492 · campus-art-bay-windows/1- · [before](research/progress-images/baselines/1ba1ff56ef011518e7f1.jpg) / [after](research/progress-images/baselines/6108b54a8e9b4eb1b6a1.jpg)
- B493 · campus-art-bay-windows/2- · [before](research/progress-images/baselines/06192722e960e4ba7b2b.jpg) / [after](research/progress-images/baselines/09392884975cf29308fc.jpg)
- B494 · campus-bancroft-facade-skin/0- · [before](research/progress-images/baselines/a370c0bc9e20e41e7dd9.jpg) / [after](research/progress-images/baselines/e56317bf9c7f37cafbc4.jpg)
- B495 · campus-bancroft-facade-skin/1- · [before](research/progress-images/baselines/d606df36a45d725adace.jpg) / [after](research/progress-images/baselines/837a817905c0952a53e7.jpg)
- B496 · campus-bancroft-photo-plane/0- · [before](research/progress-images/baselines/b0ac857a0d6660082523.jpg) / [after](research/progress-images/baselines/8be5f5919c97c6ec8df8.jpg)
- B497 · campus-bancroft-photo-plane/1- · [before](research/progress-images/baselines/999d123cfac04d67a371.jpg) / [after](research/progress-images/baselines/1447f8e217107e464003.jpg)
- B498 · campus-chavez-daylight/0- · [before](research/progress-images/baselines/4586bdb3ce0b93f23910.jpg) / [after](research/progress-images/baselines/304e114bc0780deeb46d.jpg)
- B499 · campus-chavez-daylight/1- · [before](research/progress-images/baselines/5dff07a99cd3968a549d.jpg) / [after](research/progress-images/baselines/bf3db46cfacc63213b84.jpg)
- B500 · campus-chavez-daylight/2- · [before](research/progress-images/baselines/516c00ac14e4379fcd5c.jpg) / [after](research/progress-images/baselines/9c2a1857fe94fbb01a25.jpg)
- B501 · campus-chavez-daylight/3- · [before](research/progress-images/baselines/1b2270fdb1b8927241d5.jpg) / [after](research/progress-images/baselines/824b56d84f418c4a3778.jpg)
- B502 · campus-chavez-daylight/comparison.jpg · [comparison](research/progress-images/baselines/1838f386a134681f63ca.jpg)
- B503 · campus-chavez-landings/0- · [before](research/progress-images/baselines/46fe9920a423ef3ea7fb.jpg) / [after](research/progress-images/baselines/5fef563e73b895fdd4ed.jpg)
- B504 · campus-chavez-landings/1- · [before](research/progress-images/baselines/27d8ed542791d30a8478.jpg) / [after](research/progress-images/baselines/db4dfdba3beaf5d525d6.jpg)

</details>

<details>
<summary>B505–B528 · saved experiment views</summary>

![Thumbnail index B505–B528](research/progress-images/plates/compare-022.jpg)

- B505 · campus-chavez-landings/2- · [before](research/progress-images/baselines/f4c3bf0a79a08fc2b473.jpg) / [after](research/progress-images/baselines/c22c58507e1c5aeb826f.jpg)
- B506 · campus-chavez-passage/0- · [before](research/progress-images/baselines/bf1dd7ef785d3daf4a81.jpg) / [after](research/progress-images/baselines/7629ac6245631bb72527.jpg)
- B507 · campus-chavez-passage/1- · [before](research/progress-images/baselines/2a6c2f2fd304f4292ab9.jpg) / [after](research/progress-images/baselines/caa3117fda6e0cb65e7a.jpg)
- B508 · campus-chavez-passage/2- · [before](research/progress-images/baselines/2fe0e164d6f944a78d5a.jpg) / [after](research/progress-images/baselines/d7d9b3247bb2422e4d8f.jpg)
- B509 · campus-chavez-roof-daylight/0- · [before](research/progress-images/baselines/5876e75f800e66d95602.jpg) / [after](research/progress-images/baselines/9269e82b43b06c937ab1.jpg)
- B510 · campus-chavez-roof-daylight/1- · [before](research/progress-images/baselines/fae4b0196335c3b63c90.jpg) / [after](research/progress-images/baselines/f33c661af5495eb67203.jpg)
- B511 · campus-chavez-roof-daylight/2- · [before](research/progress-images/baselines/7c29679c8fe4dfc0145b.jpg) / [after](research/progress-images/baselines/b4704c746b36d27e6bd6.jpg)
- B512 · campus-checked-planar/0- · [before](research/progress-images/baselines/8097be7fa148f40dab61.jpg) / [after](research/progress-images/baselines/01cf014f258033c860a7.jpg)
- B513 · campus-checked-planar/1- · [before](research/progress-images/baselines/3b5c72192aea43e4a805.jpg) / [after](research/progress-images/baselines/a42b8e1b7dcf69219518.jpg)
- B514 · campus-checked-planar/2- · [before](research/progress-images/baselines/1560cba8db1949d3585e.jpg) / [after](research/progress-images/baselines/2814f7d8dc8e7c5193d9.jpg)
- B515 · campus-checked-planar/3- · [before](research/progress-images/baselines/915e506bde54c8dc263b.jpg) / [after](research/progress-images/baselines/812ed9337503384154d6.jpg)
- B516 · campus-checked-planar/walking-comparison.jpg · [comparison](research/progress-images/baselines/b9247a2de1e8f80469ef.jpg)
- B517 · campus-compiled-deck-relief/0- · [before](research/progress-images/baselines/4825708ebb1c95c8a15b.jpg) / [after](research/progress-images/baselines/3c23e0e414bd46fb2fb6.jpg)
- B518 · campus-compiled-deck-relief/1- · [before](research/progress-images/baselines/b8b4178f35b89ae16dd4.jpg) / [after](research/progress-images/baselines/6a8ee9e48f089ab32de0.jpg)
- B519 · campus-compiled-deck-relief/2- · [before](research/progress-images/baselines/8e50c28f0a3c86dd7ee1.jpg) / [after](research/progress-images/baselines/b0757e2155fc36153d4f.jpg)
- B520 · campus-compiled-facade-relief/0- · [before](research/progress-images/baselines/4b878aa74728779ad998.jpg) / [after](research/progress-images/baselines/e4c5f4cdc7c3342637bb.jpg)
- B521 · campus-compiled-facade-relief/1- · [before](research/progress-images/baselines/bc5f06e0c9b4963d012f.jpg) / [after](research/progress-images/baselines/4b39141c4d5e7f836404.jpg)
- B522 · campus-compiled-facade-relief/2- · [before](research/progress-images/baselines/701c0af76d5d67341bef.jpg) / [after](research/progress-images/baselines/3118f235ac6f1ac3da52.jpg)
- B523 · campus-compiled-facade-relief/3- · [before](research/progress-images/baselines/62e2f175bd78c1d6f7b5.jpg) / [after](research/progress-images/baselines/2ec0a5833880c16c5c04.jpg)
- B524 · campus-compiled-walking-decks/0- · [before](research/progress-images/baselines/22189295e67376ef7110.jpg) / [after](research/progress-images/baselines/dafe0389f9be92bcc2cc.jpg)
- B525 · campus-compiled-walking-decks/1- · [before](research/progress-images/baselines/4bda030fdd509ef2ac15.jpg) / [after](research/progress-images/baselines/4c38ffefa0f1fac9abdc.jpg)
- B526 · campus-compiled-walking-decks/2- · [before](research/progress-images/baselines/2d70104e20e93dbe4684.jpg) / [after](research/progress-images/baselines/723aacb4d1495355fe64.jpg)
- B527 · campus-compiled-walking-decks/comparison.jpg · [comparison](research/progress-images/baselines/1e56446a561c3c133f73.jpg)
- B528 · campus-compiled-wall-bands/0- · [before](research/progress-images/baselines/8fc05487022c4100e0bf.jpg) / [after](research/progress-images/baselines/68e37e6ad5f178a4ee5d.jpg)

</details>

<details>
<summary>B529–B552 · saved experiment views</summary>

![Thumbnail index B529–B552](research/progress-images/plates/compare-023.jpg)

- B529 · campus-compiled-wall-bands/1- · [before](research/progress-images/baselines/5d5236690d96e8355908.jpg) / [after](research/progress-images/baselines/343aa06fe559ad73e8e2.jpg)
- B530 · campus-compiled-wall-bands/2- · [before](research/progress-images/baselines/ae1fffd56bf31bd9ae79.jpg) / [after](research/progress-images/baselines/4df77d755f79ec1c9c05.jpg)
- B531 · campus-compiled-wall-bands/3- · [before](research/progress-images/baselines/bc002e45d29b328d6f39.jpg) / [after](research/progress-images/baselines/a8ef88152f84988acc5b.jpg)
- B532 · campus-compiled-wall-bands/comparison.jpg · [comparison](research/progress-images/baselines/9a5f5f168fac9c506e36.jpg)
- B533 · campus-compiler-decks-guarded/0- · [before](research/progress-images/baselines/88f42c5c321199f3d0c4.jpg) / [after](research/progress-images/baselines/d34363552cbf49e877c9.jpg)
- B534 · campus-compiler-decks-guarded/1- · [before](research/progress-images/baselines/87ae3c9faa9fb6c6d793.jpg) / [after](research/progress-images/baselines/d287040c57f4f1550102.jpg)
- B535 · campus-compiler-decks-guarded/2- · [before](research/progress-images/baselines/75280c3c40e6b54ba385.jpg) / [after](research/progress-images/baselines/0ef86aa5abb0bea359b7.jpg)
- B536 · campus-coverage-preserving-roofs/0- · [before](research/progress-images/baselines/a881bb75c170bdd0b78b.jpg) / [after](research/progress-images/baselines/52d2b4dddd446bf3c385.jpg)
- B537 · campus-coverage-preserving-roofs/1- · [before](research/progress-images/baselines/349d6740ad9441612e88.jpg) / [after](research/progress-images/baselines/dc38bdb0a01316e27d24.jpg)
- B538 · campus-coverage-preserving-roofs/2- · [before](research/progress-images/baselines/4c10585b00c23694fecb.jpg) / [after](research/progress-images/baselines/07f06d8712715cf59db4.jpg)
- B539 · campus-coverage-preserving-roofs/3- · [before](research/progress-images/baselines/e8c049d5da28899c34a2.jpg) / [after](research/progress-images/baselines/389b4cbd95299f158049.jpg)
- B540 · campus-coverage-preserving-roofs/4- · [before](research/progress-images/baselines/42e4dd787d088d4554ed.jpg) / [after](research/progress-images/baselines/1c004fd48b44019f8750.jpg)
- B541 · campus-coverage-preserving-roofs/5- · [before](research/progress-images/baselines/791f3b139cbde6dc6592.jpg) / [after](research/progress-images/baselines/74a989d3dae88511b542.jpg)
- B542 · campus-coverage-preserving-roofs/6- · [before](research/progress-images/baselines/bb2191677be7fa0a2e62.jpg) / [after](research/progress-images/baselines/ebe9b590f36b6885c45c.jpg)
- B543 · campus-coverage-preserving-roofs/comparison.jpg · [comparison](research/progress-images/baselines/bec16e0ce4bdd111acf0.jpg)
- B544 · campus-crossings-guided/0- · [before](research/progress-images/baselines/90eaf3ec9b0574666754.jpg) / [after](research/progress-images/baselines/488799bebd8b17c327b3.jpg)
- B545 · campus-crossings-guided/1- · [before](research/progress-images/baselines/d344590004b1a1b94d95.jpg) / [after](research/progress-images/baselines/c1f6ba69c33fbb087639.jpg)
- B546 · campus-crossings-guided/2- · [before](research/progress-images/baselines/16e369ac1edfd05f84b7.jpg) / [after](research/progress-images/baselines/6ba8131a6fc524e1ec50.jpg)
- B547 · campus-crossings-guided/3- · [before](research/progress-images/baselines/25adf225374b9f42a761.jpg) / [after](research/progress-images/baselines/62ed7b495fb692a27a18.jpg)
- B548 · campus-dated-anchor/0- · [before](research/progress-images/baselines/498305c3050d8a6f7338.jpg) / [after](research/progress-images/baselines/826c90a0aef005f69a40.jpg)
- B549 · campus-dated-anchor/1- · [before](research/progress-images/baselines/bdb009a7a4d478945d82.jpg) / [after](research/progress-images/baselines/eb9ce34b50aa6ce1b51a.jpg)
- B550 · campus-dated-anchor/comparison.jpg · [comparison](research/progress-images/baselines/041b4ff7d30b8e41618b.jpg)
- B551 · campus-evans-covered-ring/0- · [before](research/progress-images/baselines/6a065e3f151e156c8456.jpg) / [after](research/progress-images/baselines/6ff447853a9c123c830a.jpg)
- B552 · campus-evans-covered-ring/1- · [before](research/progress-images/baselines/01a7dc02b2f7bdf631ba.jpg) / [after](research/progress-images/baselines/da25e75404ec36210a86.jpg)

</details>

<details>
<summary>B553–B576 · saved experiment views</summary>

![Thumbnail index B553–B576](research/progress-images/plates/compare-024.jpg)

- B553 · campus-evans-covered-ring/2- · [before](research/progress-images/baselines/4734aeadb14460b351ac.jpg) / [after](research/progress-images/baselines/20118b9e2b69ef8332e2.jpg)
- B554 · campus-evans-covered-ring/comparison.jpg · [comparison](research/progress-images/baselines/430bfd8da4184294108f.jpg)
- B555 · campus-evans-stair-anchor/0- · [before](research/progress-images/baselines/558b259fd1f07866073a.jpg) / [after](research/progress-images/baselines/739a71a3bc09d38ea633.jpg)
- B556 · campus-evans-stair-anchor/1- · [before](research/progress-images/baselines/989fdccfc342e99b48cc.jpg) / [after](research/progress-images/baselines/b8a560fcb69263f8c6e3.jpg)
- B557 · campus-evans-stair-anchor/comparison.jpg · [comparison](research/progress-images/baselines/b63148f5b6c4414a874e.jpg)
- B558 · campus-evans-stair-link/0- · [before](research/progress-images/baselines/5efd4b22cbf303d1a3e6.jpg) / [after](research/progress-images/baselines/dd01b2111122156f5bdf.jpg)
- B559 · campus-evans-stair-link/1- · [before](research/progress-images/baselines/6000bdf549322e411ce4.jpg) / [after](research/progress-images/baselines/d347776f1812c7e96c3c.jpg)
- B560 · campus-evans-stair-link/comparison.jpg · [comparison](research/progress-images/baselines/65462fea8ce332dbd734.jpg)
- B561 · campus-flush-link/0- · [before](research/progress-images/baselines/83ea93fd873d6099422f.jpg) / [after](research/progress-images/baselines/ddbb2d75acf9f8eab423.jpg)
- B562 · campus-flush-link/1- · [before](research/progress-images/baselines/836abe92fa24b1647f33.jpg) / [after](research/progress-images/baselines/a0734bfff5e140fcde91.jpg)
- B563 · campus-flush-link/comparison.jpg · [comparison](research/progress-images/baselines/735d528c533de987a59e.jpg)
- B564 · campus-foothill-unified/0- · [before](research/progress-images/baselines/805a1a2674d7af9964c2.jpg) / [after](research/progress-images/baselines/83b998e048f9d64ddc1f.jpg)
- B565 · campus-foothill-unified/1- · [before](research/progress-images/baselines/4d0ce8569eeceb4298a9.jpg) / [after](research/progress-images/baselines/34cca1feb5270c487fc6.jpg)
- B566 · campus-foothill-unified/comparison.jpg · [comparison](research/progress-images/baselines/941eae2ec5b82d081bca.jpg)
- B567 · campus-foothill-upper-infill/0- · [before](research/progress-images/baselines/c22b13b9d4610c0254e9.jpg) / [after](research/progress-images/baselines/f3089cad03f3554d2228.jpg)
- B568 · campus-foothill-upper-infill/1- · [before](research/progress-images/baselines/5cbc57d4ce822af99035.jpg) / [after](research/progress-images/baselines/e9b3123627560ecb55ef.jpg)
- B569 · campus-foothill-upper-infill/comparison.jpg · [comparison](research/progress-images/baselines/9fe3a47cacb66a50e6aa.jpg)
- B570 · campus-frontage-paving/0- · [before](research/progress-images/baselines/79b1474b2a79354cefe1.jpg) / [after](research/progress-images/baselines/bad5ead85a614a69e987.jpg)
- B571 · campus-frontage-paving/1- · [before](research/progress-images/baselines/3a82bcd0c42ad9d0fe6e.jpg) / [after](research/progress-images/baselines/8c816bca0014cc251a70.jpg)
- B572 · campus-graded-piers/0- · [before](research/progress-images/baselines/ecf473847d73b0b62cec.jpg) / [after](research/progress-images/baselines/e79c95974ffe14a24b75.jpg)
- B573 · campus-graded-piers/1- · [before](research/progress-images/baselines/b75d08b6f4b1566f92d6.jpg) / [after](research/progress-images/baselines/e9467097db4a8d40e986.jpg)
- B574 · campus-graded-piers/2- · [before](research/progress-images/baselines/02c1c42b43e55b7760a0.jpg) / [after](research/progress-images/baselines/d2a0cde824cf5171b8c4.jpg)
- B575 · campus-graded-piers/3- · [before](research/progress-images/baselines/693c8dab26c4121d16ed.jpg) / [after](research/progress-images/baselines/bf16365b082be9a42346.jpg)
- B576 · campus-hearst-2018-divider/0- · [before](research/progress-images/baselines/8882b16eadec77d8ba6e.jpg) / [after](research/progress-images/baselines/dc8431ce3df2396719b1.jpg)

</details>

<details>
<summary>B577–B600 · saved experiment views</summary>

![Thumbnail index B577–B600](research/progress-images/plates/compare-025.jpg)

- B577 · campus-hearst-2018-window/0- · [before](research/progress-images/baselines/1d293b259d15fbdba4f1.jpg) / [after](research/progress-images/baselines/390d366d1f3aaed43f92.jpg)
- B578 · campus-hearst-2018-window/window-comparison.jpg · [comparison](research/progress-images/baselines/ef18b24fdf20ee3e95a8.jpg)
- B579 · campus-hearst-auto-openings/0- · [before](research/progress-images/baselines/4603460f8b152512604f.jpg) / [after](research/progress-images/baselines/794047ef808a0fe4793a.jpg)
- B580 · campus-hearst-side-extent/0- · [before](research/progress-images/baselines/686eca3e838fe271c6d8.jpg) / [after](research/progress-images/baselines/35753490ed4355c983b7.jpg)
- B581 · campus-hearst-side-extent/1- · [before](research/progress-images/baselines/00e383b8b739a071dc74.jpg) / [after](research/progress-images/baselines/5287001f72a76e70e763.jpg)
- B582 · campus-hearst-side-extent/east-comparison.jpg · [comparison](research/progress-images/baselines/2eb2d206a768302a8b8d.jpg)
- B583 · campus-joined-holdout-roofs/0- · [before](research/progress-images/baselines/78ec561494ffefa0eb38.jpg) / [after](research/progress-images/baselines/b8cb3c41f918384cfa0c.jpg)
- B584 · campus-joined-holdout-roofs/1- · [before](research/progress-images/baselines/c699c6e176db6e041a9a.jpg) / [after](research/progress-images/baselines/687c242c14430b5c5ca3.jpg)
- B585 · campus-joined-holdout-roofs/2- · [before](research/progress-images/baselines/8df84304d3f95762e10b.jpg) / [after](research/progress-images/baselines/5772a132ecb7bb567638.jpg)
- B586 · campus-joined-holdout-roofs/3- · [before](research/progress-images/baselines/91f4b8aa48ddcee69cc0.jpg) / [after](research/progress-images/baselines/64a05644c41169a02f3e.jpg)
- B587 · campus-joined-holdout-roofs/comparison.jpg · [comparison](research/progress-images/baselines/f968e5660b8503f037ab.jpg)
- B588 · campus-latimer-north-frame/0- · [before](research/progress-images/baselines/ae5519e59e443bb032fb.jpg) / [after](research/progress-images/baselines/97629f73eaf1ecbd36ee.jpg)
- B589 · campus-latimer-north-frame/1- · [before](research/progress-images/baselines/2a48caa8471d0bdb1b84.jpg) / [after](research/progress-images/baselines/524ece64dfbee43c0218.jpg)
- B590 · campus-latimer-north-supported/0- · [before](research/progress-images/baselines/9a7e93334c2c2a089404.jpg) / [after](research/progress-images/baselines/626425595409c0da08f7.jpg)
- B591 · campus-latimer-north-supported/1- · [before](research/progress-images/baselines/5e05a8c5a60598b3e0f5.jpg) / [after](research/progress-images/baselines/8c1205f707980408e268.jpg)
- B592 · campus-latimer-north-supported/comparison.jpg · [comparison](research/progress-images/baselines/4e352410cbe6adcf7554.jpg)
- B593 · campus-matched-terminal-risers/0- · [before](research/progress-images/baselines/c6523aa143f5970ee23d.jpg) / [after](research/progress-images/baselines/b3e7e56c83bbef2407a3.jpg)
- B594 · campus-matched-terminal-risers/1- · [before](research/progress-images/baselines/15f59d189cd169df5d15.jpg) / [after](research/progress-images/baselines/07c63e9508763eb200e1.jpg)
- B595 · campus-matched-terminal-risers/2- · [before](research/progress-images/baselines/64dcfd5023c6b2052a64.jpg) / [after](research/progress-images/baselines/b364af5f6081aea7c8b3.jpg)
- B596 · campus-matched-terminal-risers/comparison.jpg · [comparison](research/progress-images/baselines/3debaa0e1c3b07bbf51a.jpg)
- B597 · campus-minor-connected/0- · [before](research/progress-images/baselines/a1ef53c970ea883f1d48.jpg) / [after](research/progress-images/baselines/cbdd97d6bb758d6541f7.jpg)
- B598 · campus-minor-connected/1- · [before](research/progress-images/baselines/1a235c684655a77897aa.jpg) / [after](research/progress-images/baselines/99fba0e9044f6d746c97.jpg)
- B599 · campus-minor-connected/2- · [before](research/progress-images/baselines/e42b26ba75424e75cacc.jpg) / [after](research/progress-images/baselines/5ae66a038a8314325838.jpg)
- B600 · campus-minor-connected/comparison.jpg · [comparison](research/progress-images/baselines/7a169b96495d0f90d9e1.jpg)

</details>

<details>
<summary>B601–B624 · saved experiment views</summary>

![Thumbnail index B601–B624](research/progress-images/plates/compare-026.jpg)

- B601 · campus-minor-crossing/0- · [before](research/progress-images/baselines/06b1cd471daded10b2df.jpg) / [after](research/progress-images/baselines/704a26db65d84db2b769.jpg)
- B602 · campus-minor-crossing/1- · [before](research/progress-images/baselines/ba97721e7637f159f31f.jpg) / [after](research/progress-images/baselines/e47ef2ccd1e7a5ff76e7.jpg)
- B603 · campus-minor-crossing/2- · [before](research/progress-images/baselines/26c04a307b3ef776c33c.jpg) / [after](research/progress-images/baselines/010abb9c29dd9c65c987.jpg)
- B604 · campus-minor-deck-door/0- · [before](research/progress-images/baselines/d3ea03fb8404ad6c1865.jpg) / [after](research/progress-images/baselines/993cf461c37b453aced2.jpg)
- B605 · campus-minor-deck-door/comparison.jpg · [comparison](research/progress-images/baselines/65a384228b8cdaa92eb3.jpg)
- B606 · campus-minor-decks/0- · [before](research/progress-images/baselines/e0738c17d15fc09c06f0.jpg) / [after](research/progress-images/baselines/9a132e1f625b5f185549.jpg)
- B607 · campus-minor-decks/1- · [before](research/progress-images/baselines/97e39cf1d468dd5f3b15.jpg) / [after](research/progress-images/baselines/01378509d070086674af.jpg)
- B608 · campus-minor-decks/2- · [before](research/progress-images/baselines/51bb6627c9ca8265c066.jpg) / [after](research/progress-images/baselines/3066162f9adf5380cefd.jpg)
- B609 · campus-minor-decks/comparison.jpg · [comparison](research/progress-images/baselines/fca8b1d8faa62b53e454.jpg)
- B610 · campus-minor-extended-deck/0- · [before](research/progress-images/baselines/26b8087ebc1ecd0fc5de.jpg) / [after](research/progress-images/baselines/55102436af92365ff19e.jpg)
- B611 · campus-minor-extended-deck/1- · [before](research/progress-images/baselines/fb3f09658ac12451c364.jpg) / [after](research/progress-images/baselines/f1d6568a6402b49b49b3.jpg)
- B612 · campus-minor-extended-deck/comparison.jpg · [comparison](research/progress-images/baselines/a3b138ef9e920fe67fbd.jpg)
- B613 · campus-minor-four-decks/0- · [before](research/progress-images/baselines/687b54883cc4797c851b.jpg) / [after](research/progress-images/baselines/5483d2debe9adc633170.jpg)
- B614 · campus-minor-four-decks/1- · [before](research/progress-images/baselines/2fe67e0be94791b55b29.jpg) / [after](research/progress-images/baselines/6aa4907f7a804509927a.jpg)
- B615 · campus-minor-four-decks/2- · [before](research/progress-images/baselines/479a9006ff9c658aeefd.jpg) / [after](research/progress-images/baselines/142b653b9e70744471c9.jpg)
- B616 · campus-minor-four-decks/comparison.jpg · [comparison](research/progress-images/baselines/26504cffb9ad0c52b848.jpg)
- B617 · campus-minor-mounted-rails/0- · [before](research/progress-images/baselines/b5257b249f10f0432674.jpg) / [after](research/progress-images/baselines/d4cd9e76ec891b33b11b.jpg)
- B618 · campus-minor-mounted-rails/1- · [before](research/progress-images/baselines/32d7dad7323311733240.jpg) / [after](research/progress-images/baselines/04be072b87c7310c86cf.jpg)
- B619 · campus-minor-mounted-rails/comparison.jpg · [comparison](research/progress-images/baselines/82845c6b8186f11d4642.jpg)
- B620 · campus-minor-rails/0- · [before](research/progress-images/baselines/bbe7b7a07012d5512400.jpg) / [after](research/progress-images/baselines/f2b9a91734d3af544f4e.jpg)
- B621 · campus-minor-rails/1- · [before](research/progress-images/baselines/a5a52222e4b325376588.jpg) / [after](research/progress-images/baselines/94c47ac8ba2a15b8c7b1.jpg)
- B622 · campus-minor-rails/comparison.jpg · [comparison](research/progress-images/baselines/08e398645fd6dd56ba2b.jpg)
- B623 · campus-minor-supported-rails/0- · [before](research/progress-images/baselines/b7ca2ceed95a71241269.jpg) / [after](research/progress-images/baselines/ff09827e35a6d03c54e0.jpg)
- B624 · campus-minor-supported-rails/1- · [before](research/progress-images/baselines/6bc12424a6bc9f5b5938.jpg) / [after](research/progress-images/baselines/148db50f99c68f7f3391.jpg)

</details>

<details>
<summary>B625–B648 · saved experiment views</summary>

![Thumbnail index B625–B648](research/progress-images/plates/compare-027.jpg)

- B625 · campus-minor-supported-rails/comparison.jpg · [comparison](research/progress-images/baselines/8cb4e4b605dd8b0ef6e3.jpg)
- B626 · campus-mosswood-linked/0- · [before](research/progress-images/baselines/95a65f3104f5d08f951e.jpg) / [after](research/progress-images/baselines/d8ebc1873bbe8605e3ba.jpg)
- B627 · campus-mosswood-linked/1- · [before](research/progress-images/baselines/59719d2d0ae2724761d3.jpg) / [after](research/progress-images/baselines/0a2ab02906412483e6bb.jpg)
- B628 · campus-mosswood-overlap/0- · [before](research/progress-images/baselines/763867671bfe4efebfff.jpg) / [after](research/progress-images/baselines/3c273e50313cc11fe849.jpg)
- B629 · campus-mosswood-overlap/1- · [before](research/progress-images/baselines/79ef16793f6c13618c0c.jpg) / [after](research/progress-images/baselines/acd27e4d1daeea2594a0.jpg)
- B630 · campus-mosswood-path-join/0- · [before](research/progress-images/baselines/ad7b3cbe5563ec5f1b84.jpg) / [after](research/progress-images/baselines/b6b5e4381b9d5f590041.jpg)
- B631 · campus-mosswood-path-join/1- · [before](research/progress-images/baselines/ab0b0309346d3bb1acba.jpg) / [after](research/progress-images/baselines/a63ed7672ae17aebd2df.jpg)
- B632 · campus-mosswood-terminal/0- · [before](research/progress-images/baselines/d471d0b21d03729a531c.jpg) / [after](research/progress-images/baselines/179c4463ca43c652bf99.jpg)
- B633 · campus-mosswood-terminal/1- · [before](research/progress-images/baselines/2131924d358391e912ea.jpg) / [after](research/progress-images/baselines/9190f4c355c9f6ea9cfb.jpg)
- B634 · campus-mosswood-terminal/comparison.jpg · [comparison](research/progress-images/baselines/fc75179520c3fff7f7df.jpg)
- B635 · campus-path-span-transfer/0- · [before](research/progress-images/baselines/3bb35137c0a179421237.jpg) / [after](research/progress-images/baselines/845e6d69c35590a6248e.jpg)
- B636 · campus-path-span-transfer/1- · [before](research/progress-images/baselines/4219edadd4607f9e6c11.jpg) / [after](research/progress-images/baselines/7ce2f8cda30cb3ab85e6.jpg)
- B637 · campus-path-span-transfer/walking-comparison.jpg · [comparison](research/progress-images/baselines/d105db07261879b0beb3.jpg)
- B638 · campus-paving-corner/0- · [before](research/progress-images/baselines/55ae22c708f295217e73.jpg) / [after](research/progress-images/baselines/884456dd918aa9dae45d.jpg)
- B639 · campus-paving-corner/junction-comparison.jpg · [comparison](research/progress-images/baselines/11b8cfa6daaf671a9157.jpg)
- B640 · campus-paving-priority/0- · [before](research/progress-images/baselines/e5ffbcf89335a008f7c1.jpg) / [after](research/progress-images/baselines/c5a3bd8e62bb331b94dc.jpg)
- B641 · campus-paving-priority/overlap-comparison.jpg · [comparison](research/progress-images/baselines/dbc57874ac45effe40a1.jpg)
- B642 · campus-photo-masonry/0- · [before](research/progress-images/baselines/20c65d2387cefec55840.jpg) / [after](research/progress-images/baselines/31dd74e02d1a330b468d.jpg)
- B643 · campus-photo-masonry/1- · [before](research/progress-images/baselines/692609ad44b503da6a6e.jpg) / [after](research/progress-images/baselines/99fabe4d2bb0a73f4313.jpg)
- B644 · campus-planar-wall-bands/0- · [before](research/progress-images/baselines/f523cd76b1299f383322.jpg) / [after](research/progress-images/baselines/addc632bbf6f3a880186.jpg)
- B645 · campus-planar-wall-bands/1- · [before](research/progress-images/baselines/d37f68c5bf845337e2c1.jpg) / [after](research/progress-images/baselines/cb23260e9684940d0236.jpg)
- B646 · campus-projection-holdout/0- · [before](research/progress-images/baselines/2e3e532a2f1688a6a793.jpg) / [after](research/progress-images/baselines/e7f5c9cc5573a0e62294.jpg)
- B647 · campus-projection-holdout/1- · [before](research/progress-images/baselines/24c899d54dd5f9d83468.jpg) / [after](research/progress-images/baselines/ea07804dc369ad5e5470.jpg)
- B648 · campus-projection-holdout/10- · [before](research/progress-images/baselines/fe9c359675060ceaa9d6.jpg) / [after](research/progress-images/baselines/6fd0ce25a7c15a4513f3.jpg)

</details>

<details>
<summary>B649–B672 · saved experiment views</summary>

![Thumbnail index B649–B672](research/progress-images/plates/compare-028.jpg)

- B649 · campus-projection-holdout/11- · [before](research/progress-images/baselines/6976e315f08563852fe4.jpg) / [after](research/progress-images/baselines/ea5921a73808d3920965.jpg)
- B650 · campus-projection-holdout/2- · [before](research/progress-images/baselines/b14160fb79ae52326e68.jpg) / [after](research/progress-images/baselines/ad617fb19f07033d0f94.jpg)
- B651 · campus-projection-holdout/3- · [before](research/progress-images/baselines/662980fa4dfc9cbb10ff.jpg) / [after](research/progress-images/baselines/288e0c401c26d071c72d.jpg)
- B652 · campus-projection-holdout/4- · [before](research/progress-images/baselines/a749de2cce70a44d48dd.jpg) / [after](research/progress-images/baselines/4878b5d64ab454f731ac.jpg)
- B653 · campus-projection-holdout/5- · [before](research/progress-images/baselines/ebdf06fa921e91843f36.jpg) / [after](research/progress-images/baselines/90539bdc414193ac995e.jpg)
- B654 · campus-projection-holdout/6- · [before](research/progress-images/baselines/b34649a3c9c2c8c144dd.jpg) / [after](research/progress-images/baselines/b09cb285e3160f5ba028.jpg)
- B655 · campus-projection-holdout/7- · [before](research/progress-images/baselines/130144b69cb76709b4ed.jpg) / [after](research/progress-images/baselines/ea5599fb04dc1e4de912.jpg)
- B656 · campus-projection-holdout/8- · [before](research/progress-images/baselines/2620c4054e2e05d5c11c.jpg) / [after](research/progress-images/baselines/7ec5f8cb4179a846dfaf.jpg)
- B657 · campus-projection-holdout/9- · [before](research/progress-images/baselines/e1b78d327d61e67639ca.jpg) / [after](research/progress-images/baselines/620ba9b78f227ec24af6.jpg)
- B658 · campus-projection-holdout/comparison.jpg · [comparison](research/progress-images/baselines/e90f628d5cc8b2607516.jpg)
- B659 · campus-projection-joins/0- · [before](research/progress-images/baselines/c525b3611c351238a3c1.jpg) / [after](research/progress-images/baselines/015181837fadf2cb4d76.jpg)
- B660 · campus-projection-joins/1- · [before](research/progress-images/baselines/504b3bf15ceb695e6b3e.jpg) / [after](research/progress-images/baselines/5f417869225d8868ec23.jpg)
- B661 · campus-projection-joins/comparison.jpg · [comparison](research/progress-images/baselines/776714b87499f25dea4c.jpg)
- B662 · campus-regularized-roof-edges/0- · [before](research/progress-images/baselines/5b4da063798ab3647f0a.jpg) / [after](research/progress-images/baselines/f6d3ec594a9650c5a7b3.jpg)
- B663 · campus-regularized-roof-edges/1- · [before](research/progress-images/baselines/ed28fae416b22e35de86.jpg) / [after](research/progress-images/baselines/3d562dcb94c2e51aa3d8.jpg)
- B664 · campus-regularized-roof-edges/2- · [before](research/progress-images/baselines/b5a7c148e7f50d20f64b.jpg) / [after](research/progress-images/baselines/f7c2f54666092a1e5289.jpg)
- B665 · campus-regularized-roof-edges/3- · [before](research/progress-images/baselines/42d502e5183ccbdb75b6.jpg) / [after](research/progress-images/baselines/acba03d88ce66f257c3c.jpg)
- B666 · campus-regularized-roof-edges/4- · [before](research/progress-images/baselines/1e2381292a9c43ce5562.jpg) / [after](research/progress-images/baselines/47f38c6ef77b469a2f0c.jpg)
- B667 · campus-regularized-roof-edges/comparison.jpg · [comparison](research/progress-images/baselines/621b897ebc64b60648c9.jpg)
- B668 · campus-repeated-balconies/0- · [before](research/progress-images/baselines/b4d31c9d7f8578510645.jpg) / [after](research/progress-images/baselines/505029de85904a8c75bf.jpg)
- B669 · campus-repeated-balconies/1- · [before](research/progress-images/baselines/aabbf864ba158a68b3ee.jpg) / [after](research/progress-images/baselines/c6a45e8499bcfd6b5565.jpg)
- B670 · campus-repeated-first-echo-rails/0- · [before](research/progress-images/baselines/9bd250d932ea7d6f971d.jpg) / [after](research/progress-images/baselines/3988da81f8ebd7a70a30.jpg)
- B671 · campus-repeated-first-echo-rails/1- · [before](research/progress-images/baselines/0db136ecd217ed5e0bf8.jpg) / [after](research/progress-images/baselines/930a4bd70452cbb0d3cb.jpg)
- B672 · campus-repeated-projections/0- · [before](research/progress-images/baselines/d50b659d8659e57849af.jpg) / [after](research/progress-images/baselines/174674ecb8c7334bdc0b.jpg)

</details>

<details>
<summary>B673–B696 · saved experiment views</summary>

![Thumbnail index B673–B696](research/progress-images/plates/compare-029.jpg)

- B673 · campus-repeated-projections/1- · [before](research/progress-images/baselines/ca9c241e78f1636c703d.jpg) / [after](research/progress-images/baselines/6f23ede9acb163a640fe.jpg)
- B674 · campus-return-planar/0- · [before](research/progress-images/baselines/2ad7ef44f0173e355da1.jpg) / [after](research/progress-images/baselines/1c9ebbc20cd4397a93d3.jpg)
- B675 · campus-return-planar/1- · [before](research/progress-images/baselines/eebc3704351c12c9a9e9.jpg) / [after](research/progress-images/baselines/3a39992f318b9e4261ee.jpg)
- B676 · campus-return-planar/2- · [before](research/progress-images/baselines/c4773a52692a5e061c63.jpg) / [after](research/progress-images/baselines/733c5f09feebd44cab65.jpg)
- B677 · campus-return-planar/3- · [before](research/progress-images/baselines/8aa576b84fd60858b620.jpg) / [after](research/progress-images/baselines/193b432468652ca65b2a.jpg)
- B678 · campus-rsf-gallery/0- · [before](research/progress-images/baselines/4eba4182e9e4198c6b46.jpg) / [after](research/progress-images/baselines/5227766ed90d461735c2.jpg)
- B679 · campus-rsf-gallery/1- · [before](research/progress-images/baselines/987654826e6f0e54205d.jpg) / [after](research/progress-images/baselines/1c7fcb129d7f575e684f.jpg)
- B680 · campus-rsf-gallery/comparison.jpg · [comparison](research/progress-images/baselines/65701b3fa2f1df974828.jpg)
- B681 · campus-rsf-west-approach/0- · [before](research/progress-images/baselines/782116fec923f0e102ed.jpg) / [after](research/progress-images/baselines/bc8d1e12592b7eef1359.jpg)
- B682 · campus-rsf-west-approach/comparison.jpg · [comparison](research/progress-images/baselines/d4de07bc957a40407cbf.jpg)
- B683 · campus-rsf-west-registered/0- · [before](research/progress-images/baselines/fea744b894d4ac9246da.jpg) / [after](research/progress-images/baselines/21e05b27c5fc5745e15d.jpg)
- B684 · campus-rsf-west-registered/comparison.jpg · [comparison](research/progress-images/baselines/ab60aca1457e70a926ae.jpg)
- B685 · campus-screened-projections/0- · [before](research/progress-images/baselines/bf6901197c0c3296f9e2.jpg) / [after](research/progress-images/baselines/b89e97dd6e17058d7a6a.jpg)
- B686 · campus-spectral-projections/0- · [before](research/progress-images/baselines/b45c5e21c2836c1467fc.jpg) / [after](research/progress-images/baselines/867d555852faddad0d71.jpg)
- B687 · campus-spectral-projections/1- · [before](research/progress-images/baselines/305042810bce120ae543.jpg) / [after](research/progress-images/baselines/2bd29398a112ee1dc203.jpg)
- B688 · campus-spectral-projections/comparison.jpg · [comparison](research/progress-images/baselines/5ed9c64d51115b4f9102.jpg)
- B689 · campus-stair-beds/0- · [before](research/progress-images/baselines/1f598fa9f48426ddc5d6.jpg) / [after](research/progress-images/baselines/f4c31056a3c2db0bf446.jpg)
- B690 · campus-stair-beds/1- · [before](research/progress-images/baselines/11e58858e6e1ecc93fa6.jpg) / [after](research/progress-images/baselines/27c457b821e0e1c935d5.jpg)
- B691 · campus-stair-beds/comparison.jpg · [comparison](research/progress-images/baselines/f5eec39aa1bdd9835572.jpg)
- B692 · campus-stair-closed-beds/0- · [before](research/progress-images/baselines/16d8f599fc94b09866f2.jpg) / [after](research/progress-images/baselines/808dadd226ec45a6c546.jpg)
- B693 · campus-stair-closed-beds/1- · [before](research/progress-images/baselines/f7070efa8f5580db32c5.jpg) / [after](research/progress-images/baselines/ef719648df70954c94fd.jpg)
- B694 · campus-stair-closed-beds/comparison.jpg · [comparison](research/progress-images/baselines/d223d100960b7866835c.jpg)
- B695 · campus-stair-layout-variable/0- · [before](research/progress-images/baselines/112e8f270e775fca9834.jpg) / [after](research/progress-images/baselines/b7af72f6ddea5bb6e46f.jpg)
- B696 · campus-stair-layout-variable/comparison.jpg · [comparison](research/progress-images/baselines/458a055109e3d606082b.jpg)

</details>

<details>
<summary>B697–B720 · saved experiment views</summary>

![Thumbnail index B697–B720](research/progress-images/plates/compare-030.jpg)

- B697 · campus-stair-profiles/0- · [before](research/progress-images/baselines/efa505f2904c4a8e0d33.jpg) / [after](research/progress-images/baselines/06bd2b402cb545e2ba35.jpg)
- B698 · campus-stair-profiles/1- · [before](research/progress-images/baselines/ed82856cee8d1121fb20.jpg) / [after](research/progress-images/baselines/46f20d11e9892cacca3c.jpg)
- B699 · campus-surveyed-bridge-joined/0- · [before](research/progress-images/baselines/8788d7ee1e18def04634.jpg) / [after](research/progress-images/baselines/d2669fca430aea7b27cb.jpg)
- B700 · campus-surveyed-bridge-joined/1- · [before](research/progress-images/baselines/becff05d9618719f6358.jpg) / [after](research/progress-images/baselines/821efcfc7b1a8f6f7198.jpg)
- B701 · campus-surveyed-bridge-joined/comparison.jpg · [comparison](research/progress-images/baselines/45e9ac07895e270fef22.jpg)
- B702 · campus-surveyed-crossing-rails/0- · [before](research/progress-images/baselines/3d8ce31aa4a285287119.jpg) / [after](research/progress-images/baselines/1a13994121f08013c98f.jpg)
- B703 · campus-surveyed-crossing-rails/1- · [before](research/progress-images/baselines/f74a095ff0c0394d1cad.jpg) / [after](research/progress-images/baselines/53fa3ae5809b3b16997f.jpg)
- B704 · campus-surveyed-crossing-rails/2- · [before](research/progress-images/baselines/6e9cf4662af3d2c58918.jpg) / [after](research/progress-images/baselines/bae37cacb5ffad71a056.jpg)
- B705 · campus-surveyed-crossing-rails/3- · [before](research/progress-images/baselines/5a603424c2cee813ed95.jpg) / [after](research/progress-images/baselines/d183cc70fec70b22cc56.jpg)
- B706 · campus-surveyed-crossing-rails/comparison.jpg · [comparison](research/progress-images/baselines/d3ccdd20154565204197.jpg)
- B707 · campus-surveyed-eaves/0- · [before](research/progress-images/baselines/57fbd8377b5addd113c5.jpg) / [after](research/progress-images/baselines/081f4e12f267a64dee6b.jpg)
- B708 · campus-surveyed-eaves/1- · [before](research/progress-images/baselines/4ed1aa30da25e10ca774.jpg) / [after](research/progress-images/baselines/1d5c9c0770ba92615a1d.jpg)
- B709 · campus-surveyed-entrance-pockets/0- · [before](research/progress-images/baselines/4243aa59e46b39f6781b.jpg) / [after](research/progress-images/baselines/3da3daa3d27f6dbb6327.jpg)
- B710 · campus-surveyed-entrance-pockets/1- · [before](research/progress-images/baselines/3e4817fe34e7bd9465f1.jpg) / [after](research/progress-images/baselines/b9fe4fd15faa80217168.jpg)
- B711 · campus-surveyed-entrance-pockets/2- · [before](research/progress-images/baselines/da5e80b6704e6db39ba3.jpg) / [after](research/progress-images/baselines/2ff33173af2dfad0f27e.jpg)
- B712 · campus-surveyed-entrance-pockets/comparison.jpg · [comparison](research/progress-images/baselines/c5a5ce17e74939358ad9.jpg)
- B713 · campus-surveyed-gate/0- · [before](research/progress-images/baselines/61b037049f0f9a9018cb.jpg) / [after](research/progress-images/baselines/07987fd78b0f55f14f42.jpg)
- B714 · campus-surveyed-gate/1- · [before](research/progress-images/baselines/53ae831ed359ed46e6cd.jpg) / [after](research/progress-images/baselines/bdda82e5e7a3a0d249e1.jpg)
- B715 · campus-surveyed-gate/comparison.jpg · [comparison](research/progress-images/baselines/4b98f88ac67c9d9da7be.jpg)
- B716 · campus-surveyed-gate-seated/0- · [before](research/progress-images/baselines/b4840e6e516eb6e67399.jpg) / [after](research/progress-images/baselines/a4ec69304a6901790420.jpg)
- B717 · campus-surveyed-gate-seated/1- · [before](research/progress-images/baselines/ea0adaac8d75974d8f37.jpg) / [after](research/progress-images/baselines/57082703c05503753b0c.jpg)
- B718 · campus-surveyed-gate-seated/comparison.jpg · [comparison](research/progress-images/baselines/fa41750e4fc39c14d39e.jpg)
- B719 · campus-surveyed-gate-shared/0- · [before](research/progress-images/baselines/d044f1fd5d5d869c1e13.jpg) / [after](research/progress-images/baselines/b541d13a651376311c78.jpg)
- B720 · campus-surveyed-gate-shared/1- · [before](research/progress-images/baselines/d7b63816e082d4da88c5.jpg) / [after](research/progress-images/baselines/5e4dcde90a4a5c42faca.jpg)

</details>

<details>
<summary>B721–B744 · saved experiment views</summary>

![Thumbnail index B721–B744](research/progress-images/plates/compare-031.jpg)

- B721 · campus-surveyed-gate-shared/comparison.jpg · [comparison](research/progress-images/baselines/c38f5a7823fa05e0b70b.jpg)
- B722 · campus-surveyed-projections/0- · [before](research/progress-images/baselines/85c30d57c84757164315.jpg) / [after](research/progress-images/baselines/d2501b3886161a54ae9f.jpg)
- B723 · campus-surveyed-projections/1- · [before](research/progress-images/baselines/fa143666464a2326b7b8.jpg) / [after](research/progress-images/baselines/276f61016bc82dfb53b1.jpg)
- B724 · campus-surveyed-projections/2- · [before](research/progress-images/baselines/7357425745f109726b27.jpg) / [after](research/progress-images/baselines/4478dd8a118af5562bf5.jpg)
- B725 · campus-surveyed-sather-bridge/0- · [before](research/progress-images/baselines/498cbb974c42282bbe49.jpg) / [after](research/progress-images/baselines/0c4ffbb8d87b94077110.jpg)
- B726 · campus-surveyed-sather-bridge/1- · [before](research/progress-images/baselines/082ae8607af6102fe021.jpg) / [after](research/progress-images/baselines/4100f9e51257026beb9d.jpg)
- B727 · campus-surveyed-stair-approaches/0- · [before](research/progress-images/baselines/59948a2f1acfcadf0660.jpg) / [after](research/progress-images/baselines/4bef4260910a13e1d279.jpg)
- B728 · campus-surveyed-stair-approaches/1- · [before](research/progress-images/baselines/3708e0fce2456fb34e0e.jpg) / [after](research/progress-images/baselines/c187dd40a52f056fb80e.jpg)
- B729 · campus-surveyed-stair-approaches/2- · [before](research/progress-images/baselines/5be706204b63272598e0.jpg) / [after](research/progress-images/baselines/a8c7a4a90fc6413871d6.jpg)
- B730 · campus-surveyed-stair-approaches/comparison.jpg · [comparison](research/progress-images/baselines/71c4be80b549e6f75c65.jpg)
- B731 · campus-surveyed-wall-members/0- · [before](research/progress-images/baselines/3e4519d240e8ea3e2aa0.jpg) / [after](research/progress-images/baselines/e32ae9b6c8fe97dc0443.jpg)
- B732 · campus-surveyed-wall-members/1- · [before](research/progress-images/baselines/7b43084203faa008594e.jpg) / [after](research/progress-images/baselines/10d4cb78768308f92fda.jpg)
- B733 · campus-surveyed-wall-members/2- · [before](research/progress-images/baselines/b4d9d5a7e8e3214a16d0.jpg) / [after](research/progress-images/baselines/0f1786f25e3f17965367.jpg)
- B734 · campus-surveyed-wall-members/3- · [before](research/progress-images/baselines/aeb4de175b572d42f86b.jpg) / [after](research/progress-images/baselines/fb064e3886e146d693cd.jpg)
- B735 · campus-surveyed-wall-members/4- · [before](research/progress-images/baselines/01ac8780181185a4e729.jpg) / [after](research/progress-images/baselines/d18015020399ba72b756.jpg)
- B736 · campus-surveyed-wall-members/comparison.jpg · [comparison](research/progress-images/baselines/3bf890c3fbe56f101f5f.jpg)
- B737 · campus-terminal-risers/0- · [before](research/progress-images/baselines/9c2c7b4e90c3a48e6f51.jpg) / [after](research/progress-images/baselines/0b397b14402639c9f010.jpg)
- B738 · campus-terminal-risers/1- · [before](research/progress-images/baselines/ca6c3a3366c5d25ce385.jpg) / [after](research/progress-images/baselines/2c10db33cdf846ebce07.jpg)
- B739 · campus-terminal-risers/2- · [before](research/progress-images/baselines/c55f2e3d8dc9663441a3.jpg) / [after](research/progress-images/baselines/c988b7167c868eec5008.jpg)
- B740 · campus-terrace-link/0- · [before](research/progress-images/baselines/d6cb5158619c72b85e2d.jpg) / [after](research/progress-images/baselines/05d98784217f6bab64eb.jpg)
- B741 · campus-terrace-link/1- · [before](research/progress-images/baselines/01809a61189b8a6f2e81.jpg) / [after](research/progress-images/baselines/726b1357a8546eca3ed4.jpg)
- B742 · campus-terrace-pier-profile/0- · [before](research/progress-images/baselines/6b56782bd75da3a151a5.jpg) / [after](research/progress-images/baselines/2427698cbc5609b4d3d0.jpg)
- B743 · campus-terrace-pier-profile/1- · [before](research/progress-images/baselines/c5df8854c15853c875af.jpg) / [after](research/progress-images/baselines/5e01eb8348dab377b774.jpg)
- B744 · campus-terrace-pier-profile/2- · [before](research/progress-images/baselines/510f38b952b660b85f42.jpg) / [after](research/progress-images/baselines/ea4fbe5ae7b7e27be561.jpg)

</details>

<details>
<summary>B745–B768 · saved experiment views</summary>

![Thumbnail index B745–B768](research/progress-images/plates/compare-032.jpg)

- B745 · campus-terrace-pier-profile/3- · [before](research/progress-images/baselines/e3d3f45d4d7f200f3696.jpg) / [after](research/progress-images/baselines/a425e7eff70c17424e02.jpg)
- B746 · campus-terrace-pier-profile/4- · [before](research/progress-images/baselines/334b5d9fc3275ab98226.jpg) / [after](research/progress-images/baselines/a16da5d2bad0e087133b.jpg)
- B747 · campus-terrace-pier-profile/5- · [before](research/progress-images/baselines/60b3733e51c1c4eb8829.jpg) / [after](research/progress-images/baselines/dfbfa0365d04b2877fb5.jpg)
- B748 · campus-terrace-pier-profile/comparison.jpg · [comparison](research/progress-images/baselines/ae7a66a6488540687c6b.jpg)
- B749 · campus-transferred-observed-panes/0- · [before](research/progress-images/baselines/781729c3b9e03d7b2563.jpg) / [after](research/progress-images/baselines/d9a8d59f1439342bfcca.jpg)
- B750 · campus-transferred-observed-panes/1- · [before](research/progress-images/baselines/8879753250f99a5f2c25.jpg) / [after](research/progress-images/baselines/1c9436cfb2176e51043d.jpg)
- B751 · campus-transferred-wall-ledges/0- · [before](research/progress-images/baselines/aaf84ef7cb14a7d22e93.jpg) / [after](research/progress-images/baselines/f0752b33bec2395af64d.jpg)
- B752 · campus-transferred-wall-ledges/1- · [before](research/progress-images/baselines/56311fcd1f9918880dde.jpg) / [after](research/progress-images/baselines/3fb1a8eb0721caee9f6e.jpg)
- B753 · campus-transferred-wall-ledges/comparison.jpg · [comparison](research/progress-images/baselines/d34b13ca4d7f0a37cbfe.jpg)
- B754 · campus-welded-apertures/0- · [before](research/progress-images/baselines/8b324ca47617eee10615.jpg) / [after](research/progress-images/baselines/36943bafabdb69004593.jpg)
- B755 · campus-welded-apertures/1- · [before](research/progress-images/baselines/aaed23d99064f4ee9dcb.jpg) / [after](research/progress-images/baselines/d5181f93698c47458387.jpg)
- B756 · campus-welded-apertures/2- · [before](research/progress-images/baselines/2bbd81289abd4fb68dec.jpg) / [after](research/progress-images/baselines/2cbbdc511653d05d784d.jpg)
- B757 · campus-welded-apertures/3- · [before](research/progress-images/baselines/0db862cafa0ec98f385c.jpg) / [after](research/progress-images/baselines/b680dae67aed82f039f8.jpg)
- B758 · campus-welded-apertures/comparison.jpg · [comparison](research/progress-images/baselines/7d545cf1c3498df07ce5.jpg)
- B759 · campus-wickson-planar-library/0- · [before](research/progress-images/baselines/14bd303aefc835dee91d.jpg) / [after](research/progress-images/baselines/327c3deee8a663a3a5d9.jpg)
- B760 · campus-wickson-planar-library/1- · [before](research/progress-images/baselines/4d5d87fc9ffd7f29e723.jpg) / [after](research/progress-images/baselines/9f4231641943c51aee80.jpg)
- B761 · campus-wickson-planar-library/2- · [before](research/progress-images/baselines/1ee3ccdc03a9128b7dc9.jpg) / [after](research/progress-images/baselines/6174d61b183056f0c9be.jpg)
- B762 · campus-wickson-planar-library/3- · [before](research/progress-images/baselines/246f738c6136de9b8866.jpg) / [after](research/progress-images/baselines/aa6ae1c3056652c34cd4.jpg)
- B763 · campus-wickson-planar-library/moffitt-comparison.jpg · [comparison](research/progress-images/baselines/2dacd82e1fe28f5ea3eb.jpg)
- B764 · davis-survey-bounded/0- · [before](research/progress-images/baselines/39725ad164203098c49d.jpg) / [after](research/progress-images/baselines/e2e8399bc6b26d0a2a49.jpg)
- B765 · davis-survey-bounded/comparison.jpg · [comparison](research/progress-images/baselines/d3b88bf0d8c906021e7f.jpg)
- B766 · evans-recess-reveal/0- · [before](research/progress-images/baselines/cc2424a401c386296ad0.jpg) / [after](research/progress-images/baselines/63cdfa6f4d8d5be2db52.jpg)
- B767 · giannini-planes/clay-comparison.png · [comparison](research/progress-images/baselines/e87f569d5fe00d402ef5.jpg)
- B768 · global-atlas-heights/berkeley/0- · [before](research/progress-images/baselines/eb7597b85a49aac5b01c.jpg) / [after](research/progress-images/baselines/fa324027855c8b696591.jpg)

</details>

<details>
<summary>B769–B792 · saved experiment views</summary>

![Thumbnail index B769–B792](research/progress-images/plates/compare-033.jpg)

- B769 · global-atlas-heights/berkeley/gilman-comparison.jpg · [comparison](research/progress-images/baselines/218f26264646ae7994bf.jpg)
- B770 · global-bbox-source-audit/berkeley-access/0- · [before](research/progress-images/baselines/98a0047d9f6f26695ae7.jpg) / [after](research/progress-images/baselines/c006fcc65977dac04d88.jpg)
- B771 · global-bbox-source-audit/berkeley-access/entrance-comparison.jpg · [comparison](research/progress-images/baselines/a7f51c04b5eed8a258cb.jpg)
- B772 · global-bbox-source-audit/berkeley-painted/0- · [before](research/progress-images/baselines/316fa3c6cddbec1e7d9d.jpg) / [after](research/progress-images/baselines/bd74e63fab73b653a9c0.jpg)
- B773 · global-bbox-source-audit/berkeley-planar/0- · [before](research/progress-images/baselines/577275bba2058f40693a.jpg) / [after](research/progress-images/baselines/5c4d33b4665796927888.jpg)
- B774 · global-bbox-source-audit/berkeley-planar/comparison.jpg · [comparison](research/progress-images/baselines/1d8fa38a8a72ae2bb2dd.jpg)
- B775 · global-bbox-source-audit/berkeley-roof-levels/0- · [before](research/progress-images/baselines/21b0ec67155a6e5736b2.jpg) / [after](research/progress-images/baselines/3584a785886412f9680e.jpg)
- B776 · global-bbox-source-audit/berkeley-roof-levels/comparison.jpg · [comparison](research/progress-images/baselines/87a1dba9029e8a593267.jpg)
- B777 · global-domes/berkeley/0- · [before](research/progress-images/baselines/64b2e74a02eecd25735b.jpg) / [after](research/progress-images/baselines/8648689a558e5c757ef7.jpg)
- B778 · global-domes/berkeley/1- · [before](research/progress-images/baselines/ac5dd20836d096683bae.jpg) / [after](research/progress-images/baselines/03b22498a1051ffda104.jpg)
- B779 · global-domes/berkeley/comparison.jpg · [comparison](research/progress-images/baselines/a1430ba4cc326eb116cb.jpg)
- B780 · global-door-thresholds/berkeley/0- · [before](research/progress-images/baselines/0d965f7ba9c00a339174.jpg) / [after](research/progress-images/baselines/51528f1527853d2a2d75.jpg)
- B781 · global-feature-inventory/berkeley/0- · [before](research/progress-images/baselines/adc2d8098658a2bb5f0e.jpg) / [after](research/progress-images/baselines/91ec29598f1cb18f98a0.jpg)
- B782 · global-height-prior/berkeley-neighbors/0- · [before](research/progress-images/baselines/867cf21a0cac16ec05bf.jpg) / [after](research/progress-images/baselines/4168bd4f47d00ae777a8.jpg)
- B783 · global-linear-seating/berkeley/0- · [before](research/progress-images/baselines/ed98df10efd7302885af.jpg) / [after](research/progress-images/baselines/ea07bcc1400f3f9a0bff.jpg)
- B784 · global-linear-seating/berkeley/bench-comparison.jpg · [comparison](research/progress-images/baselines/4e299d88c1c5c27f35eb.jpg)
- B785 · global-linear-seating/first/0- · [before](research/progress-images/baselines/0787f2ae514e401b2578.jpg) / [after](research/progress-images/baselines/9eb6bb0a23d6857b8318.jpg)
- B786 · global-path-bends/berkeley/0- · [before](research/progress-images/baselines/8a7218b89ebc761602c5.jpg) / [after](research/progress-images/baselines/3d8cf6860086e853cb14.jpg)
- B787 · global-path-bends/final/0- · [before](research/progress-images/baselines/2c060c0f8f60c4a4d45b.jpg) / [after](research/progress-images/baselines/331a63746c57829defd0.jpg)
- B788 · global-path-bends/final/path-comparison.jpg · [comparison](research/progress-images/baselines/c29e73cbf68b70896073.jpg)
- B789 · global-path-bends/pass2/0- · [before](research/progress-images/baselines/d02b18eebd95672b5485.jpg) / [after](research/progress-images/baselines/0bcdc75151822836bac6.jpg)
- B790 · global-path-bends/pass2/path-comparison.jpg · [comparison](research/progress-images/baselines/29982a7e016757c43f09.jpg)
- B791 · global-path-canopies/berkeley/0- · [before](research/progress-images/baselines/96a90343d71481ddabea.jpg) / [after](research/progress-images/baselines/48f078fb47f6e546ca05.jpg)
- B792 · global-path-canopies/final/0- · [before](research/progress-images/baselines/31143af80b5993acc53e.jpg) / [after](research/progress-images/baselines/96b3362923dafa388304.jpg)

</details>

<details>
<summary>B793–B816 · saved experiment views</summary>

![Thumbnail index B793–B816](research/progress-images/plates/compare-034.jpg)

- B793 · global-stair-rails/berkeley/0- · [before](research/progress-images/baselines/d3b11bc8fd5c2555c4e4.jpg) / [after](research/progress-images/baselines/6759f377b57314028395.jpg)
- B794 · greenhouse-surveyed-ridges/0- · [before](research/progress-images/baselines/3ca31eb44ae941a65d18.jpg) / [after](research/progress-images/baselines/9233fb13c4659e00b240.jpg)
- B795 · greenhouse-surveyed-ridges/1- · [before](research/progress-images/baselines/92574c890fa6e612d977.jpg) / [after](research/progress-images/baselines/955d086f4e60c5e4a6d1.jpg)
- B796 · greenhouse-surveyed-ridges/2- · [before](research/progress-images/baselines/0ef28f8abf56d1c4bc80.jpg) / [after](research/progress-images/baselines/26d7f8e7c0f337557402.jpg)
- B797 · greenhouse-surveyed-ridges/comparison.jpg · [comparison](research/progress-images/baselines/c88bbf91d0847f6c76ce.jpg)
- B798 · li-ka-all-echo-frame/0- · [before](research/progress-images/baselines/536349b931f7c8dbb680.jpg) / [after](research/progress-images/baselines/def9b20c5346624cd315.jpg)
- B799 · li-ka-all-echo-frame/1- · [before](research/progress-images/baselines/1c68299a7943dd6d01e1.jpg) / [after](research/progress-images/baselines/4a88d7a3907e344f2823.jpg)
- B800 · li-ka-all-echo-frame/2- · [before](research/progress-images/baselines/549d60d0643e96dc33f2.jpg) / [after](research/progress-images/baselines/4be429a26e8e7fe2712f.jpg)
- B801 · li-ka-all-echo-frame/comparison.jpg · [comparison](research/progress-images/baselines/d507be767ea7a34656bb.jpg)
- B802 · li-ka-auto-layers/0- · [before](research/progress-images/baselines/711fb3d533a5e5a71fc1.jpg) / [after](research/progress-images/baselines/8de8680a1f2938429795.jpg)
- B803 · li-ka-auto-layers/1- · [before](research/progress-images/baselines/3ad1d37054d804c54830.jpg) / [after](research/progress-images/baselines/31c3f36b14d09d1d696c.jpg)
- B804 · li-ka-auto-layers/2- · [before](research/progress-images/baselines/a73ed6011a41992ffd12.jpg) / [after](research/progress-images/baselines/d81886f73d3b16395585.jpg)
- B805 · li-ka-auto-layers/comparison.jpg · [comparison](research/progress-images/baselines/d42df653f1a02e2116a4.jpg)
- B806 · li-ka-frame-ends/0- · [before](research/progress-images/baselines/d00008927771224caf2b.jpg) / [after](research/progress-images/baselines/ce83a8f9ccb9a4738c2a.jpg)
- B807 · li-ka-frame-ends/1- · [before](research/progress-images/baselines/8fb5d505e6a819cc2266.jpg) / [after](research/progress-images/baselines/97323c865d787b88174f.jpg)
- B808 · li-ka-frame-ends/2- · [before](research/progress-images/baselines/de42a2f61ab52920f9c3.jpg) / [after](research/progress-images/baselines/230e2333547ca542e303.jpg)
- B809 · li-ka-open-roof/0- · [before](research/progress-images/baselines/ea8e832749a1470bf9bc.jpg) / [after](research/progress-images/baselines/c0a1bbb71899b0002984.jpg)
- B810 · li-ka-open-roof/1- · [before](research/progress-images/baselines/0cb9f0db8e268ed4680b.jpg) / [after](research/progress-images/baselines/977aecf79b9e66b53adc.jpg)
- B811 · li-ka-open-roof/2- · [before](research/progress-images/baselines/97d2271834383187f1fe.jpg) / [after](research/progress-images/baselines/c31a9e9028b02058bdb5.jpg)
- B812 · li-ka-part-roofs/0- · [before](research/progress-images/baselines/48293ab593b3a7f3e396.jpg) / [after](research/progress-images/baselines/907a132a587b20b100df.jpg)
- B813 · li-ka-pulse-surface/0- · [before](research/progress-images/baselines/179fdf0b3fedfa6a4def.jpg) / [after](research/progress-images/baselines/ff5526e2ebc80f396dbf.jpg)
- B814 · li-ka-pulse-surface/1- · [before](research/progress-images/baselines/3a72ffc0d116dd987dbe.jpg) / [after](research/progress-images/baselines/fb7b17edfa7f369e478f.jpg)
- B815 · li-ka-pulse-surface/2- · [before](research/progress-images/baselines/c33e8bb912cb37ced5fa.jpg) / [after](research/progress-images/baselines/4ba7a68ea842a565dd83.jpg)
- B816 · li-ka-pulse-surface/comparison.jpg · [comparison](research/progress-images/baselines/48995344c6da66623767.jpg)

</details>

<details>
<summary>B817–B840 · saved experiment views</summary>

![Thumbnail index B817–B840](research/progress-images/plates/compare-035.jpg)

- B817 · magnes-measured-eave/0- · [before](research/progress-images/baselines/120b0bbb0ed48a5439b9.jpg) / [after](research/progress-images/baselines/9acf00049709f3a3b912.jpg)
- B818 · magnes-measured-parapet/0- · [before](research/progress-images/baselines/9a83959522c3dd46c20e.jpg) / [after](research/progress-images/baselines/9bae7bc4d76466e93fc0.jpg)
- B819 · magnes-measured-parapet/comparison.jpg · [comparison](research/progress-images/baselines/aab18618febda3897b24.jpg)
- B820 · north-gate-casement-finish/0- · [before](research/progress-images/baselines/06a09e11e5becea49379.jpg) / [after](research/progress-images/baselines/ecc1c856df8ab1bc8375.jpg)
- B821 · north-gate-casement-finish/comparison.jpg · [comparison](research/progress-images/baselines/111400bfd24827112809.jpg)
- B822 · north-gate-casement-trial/0- · [before](research/progress-images/baselines/2170da28d4698db5163f.jpg) / [after](research/progress-images/baselines/53f373cedd91e6f24aa1.jpg)
- B823 · north-gate-casement-trial/comparison.jpg · [comparison](research/progress-images/baselines/31c7917396be91a651ba.jpg)
- B824 · north-gate-curb-crosswalk/0- · [before](research/progress-images/baselines/4c776200da343054a12a.jpg) / [after](research/progress-images/baselines/06c785e836c6cb580c06.jpg)
- B825 · north-gate-curb-crosswalk/comparison.jpg · [comparison](research/progress-images/baselines/8d5043b6d2147b7eb746.jpg)
- B826 · north-gate-junction-surface/0- · [before](research/progress-images/baselines/51487ae429da0622606e.jpg) / [after](research/progress-images/baselines/dad06c6747b977e08f1d.jpg)
- B827 · north-gate-junction-surface/comparison.jpg · [comparison](research/progress-images/baselines/29a6fe948c4bc13d121d.jpg)
- B828 · north-gate-studio-bays/0- · [before](research/progress-images/baselines/7ab5880060ee96b40b82.jpg) / [after](research/progress-images/baselines/d5ebe0a7434becf977fe.jpg)
- B829 · north-gate-studio-bays/comparison.jpg · [comparison](research/progress-images/baselines/4b383475f2ec1f21febb.jpg)
- B830 · north-gate-survey-crosswalk/0- · [before](research/progress-images/baselines/15826cab72cb2c993e91.jpg) / [after](research/progress-images/baselines/bc1ba2b32ac1f74dae84.jpg)
- B831 · north-gate-survey-crosswalk/comparison.jpg · [comparison](research/progress-images/baselines/30e6bf7d2c6c254b2ff9.jpg)
- B832 · north-gate-wall-finish/0- · [before](research/progress-images/baselines/25f74e7705f60329bff3.jpg) / [after](research/progress-images/baselines/9b9243d3ba8141399745.jpg)
- B833 · north-gate-wall-finish/1- · [before](research/progress-images/baselines/07bb38457a1371d9323a.jpg) / [after](research/progress-images/baselines/f40615e4ca5c1dd5a71e.jpg)
- B834 · north-gate-wall-finish/comparison.jpg · [comparison](research/progress-images/baselines/a1223034293484a122ec.jpg)
- B835 · oakland-compiled-wall-members/0- · [before](research/progress-images/baselines/4abaa259fbb355de21e0.jpg) / [after](research/progress-images/baselines/722704ee5543ccfbdfc7.jpg)
- B836 · oakland-compiled-wall-members/comparison.jpg · [comparison](research/progress-images/baselines/557e9cfbb0bf772e9e6f.jpg)
- B837 · oakland-roof-height-half/0- · [before](research/progress-images/baselines/33c08a2fac006fcdec5e.jpg) / [after](research/progress-images/baselines/28f9574d60ba030fb54f.jpg)
- B838 · oakland-tactile-segments/after/0- · [before](research/progress-images/baselines/493f8f4af48c464bfa86.jpg) / [after](research/progress-images/baselines/f9f5adfd604086b80ddc.jpg)
- B839 · oxford-surveyed-ledge/0- · [before](research/progress-images/baselines/d9889c3e347fc7109786.jpg) / [after](research/progress-images/baselines/cb4446057f4a23c11b6b.jpg)
- B840 · oxford-surveyed-ledge/1- · [before](research/progress-images/baselines/6c2cfa60595354e953f2.jpg) / [after](research/progress-images/baselines/88715bf04ead70747065.jpg)

</details>

<details>
<summary>B841–B864 · saved experiment views</summary>

![Thumbnail index B841–B864](research/progress-images/plates/compare-036.jpg)

- B841 · oxford-surveyed-ledge/comparison.jpg · [comparison](research/progress-images/baselines/73e63f9a424e1ea700b5.jpg)
- B842 · retaining-wall-profile/berkeley/0- · [before](research/progress-images/baselines/db878bd7a4580e10cbc7.jpg) / [after](research/progress-images/baselines/10bd651f18bd78c9ac69.jpg)
- B843 · retaining-wall-profile/berkeley/comparison.jpg · [comparison](research/progress-images/baselines/6b61820045dd4115d644.jpg)
- B844 · retaining-wall-profile/breakline/0- · [before](research/progress-images/baselines/18381fc16a2f8ceec181.jpg) / [after](research/progress-images/baselines/00753fc137957c36b7ff.jpg)
- B845 · retaining-wall-profile/breakline/comparison.jpg · [comparison](research/progress-images/baselines/144d7f31512ed44496e8.jpg)
- B846 · retaining-wall-profile/breakline-smooth/0- · [before](research/progress-images/baselines/30ee59f15495254020ce.jpg) / [after](research/progress-images/baselines/f08378594ecb9e67923c.jpg)
- B847 · retaining-wall-profile/breakline-smooth/comparison.jpg · [comparison](research/progress-images/baselines/22df973cf94165353a1e.jpg)
- B848 · retaining-wall-profile/protected/0- · [before](research/progress-images/baselines/6db453ee5283f1684f3a.jpg) / [after](research/progress-images/baselines/7f4b24db61f4859e339c.jpg)
- B849 · retaining-wall-profile/stairs-comparison.jpg · [comparison](research/progress-images/baselines/1e04a99ec6abb6b16d81.jpg)
- B850 · roof-sections-checked-w24025048/0- · [before](research/progress-images/baselines/5c28840323c51dba3bcc.jpg) / [after](research/progress-images/baselines/2b24a203ca20c994632f.jpg)
- B851 · roof-sections-checked-w24025048/1- · [before](research/progress-images/baselines/dfcf130fcd15a6108beb.jpg) / [after](research/progress-images/baselines/5d9d96d7bbf2fbd7ca92.jpg)
- B852 · roof-sections-checked-w24025048/comparison.jpg · [comparison](research/progress-images/baselines/0c89acdd31ef82620d8b.jpg)
- B853 · roof-sections-foundation-w24025048/0- · [before](research/progress-images/baselines/6f79f5b0a6871a2d0430.jpg) / [after](research/progress-images/baselines/12d161f67fda4081f3ba.jpg)
- B854 · roof-sections-foundation-w24025048/1- · [before](research/progress-images/baselines/926bb9b078f220190180.jpg) / [after](research/progress-images/baselines/9cdf0c948cb673060e95.jpg)
- B855 · roof-sections-foundation-w24025048/roof-comparison.jpg · [comparison](research/progress-images/baselines/54eb473bd21b0264b675.jpg)
- B856 · roof-sections-inset-r1734951/0- · [before](research/progress-images/baselines/451d63062fce4e01752c.jpg) / [after](research/progress-images/baselines/d6104f78e2d84870c375.jpg)
- B857 · roof-sections-inset-r1734951/1- · [before](research/progress-images/baselines/9731c41bf3a05cbc52fc.jpg) / [after](research/progress-images/baselines/af1971fe62080a606aa4.jpg)
- B858 · south-hall-final/photo-baseline-reconstruction.jpg · [comparison](research/progress-images/baselines/6f71643b2f76a82a0916.jpg)
- B859 · south-hall-final/south-hall-four-sides.jpg · [comparison](research/progress-images/baselines/827fcdfc9a757b682733.jpg)
- B860 · south-hall-grade/photo-baseline-reconstruction.jpg · [comparison](research/progress-images/baselines/4c84fc590d0d572b0b15.jpg)
- B861 · south-hall-grade/south-hall-four-sides.jpg · [comparison](research/progress-images/baselines/55a2f9be5db17299d34a.jpg)
- B862 · valley-photo/panel-only/0- · [before](research/progress-images/baselines/1f114a35c4adbe09670d.jpg) / [after](research/progress-images/baselines/e21fdb27f74ad0b0f831.jpg)
- B863 · valley-photo/panel-only/1- · [before](research/progress-images/baselines/97e0e88b48562baf6238.jpg) / [after](research/progress-images/baselines/4225b001978eedbf371b.jpg)
- B864 · valley-photo/panel-only/comparison.jpg · [comparison](research/progress-images/baselines/d242dc2fe61bf18b9451.jpg)

</details>

<details>
<summary>B865–B872 · saved experiment views</summary>

![Thumbnail index B865–B872](research/progress-images/plates/compare-037.jpg)

- B865 · valley-section-preview/0- · [before](research/progress-images/baselines/7327e31e978540d6ec21.jpg) / [after](research/progress-images/baselines/5aa3af9b18c3ef2e446b.jpg)
- B866 · valley-section-preview/1- · [before](research/progress-images/baselines/4811d3d5a3725d0cbc28.jpg) / [after](research/progress-images/baselines/f895d6e6d282b3933e73.jpg)
- B867 · valley-section-preview/comparison.jpg · [comparison](research/progress-images/baselines/be7c2159ede9fd876d76.jpg)
- B868 · wheeler-compact-landing/0- · [before](research/progress-images/baselines/d54093e8e00b8339b40f.jpg) / [after](research/progress-images/baselines/72f813accc80725ae803.jpg)
- B869 · wheeler-compact-landing/comparison.jpg · [comparison](research/progress-images/baselines/7685f460642d25b668c3.jpg)
- B870 · wheeler-survey-landing/0- · [before](research/progress-images/baselines/8b191509b93744be85c1.jpg) / [after](research/progress-images/baselines/672fe8c70aef84f0b1ad.jpg)
- B871 · wheeler-survey-landing/comparison.jpg · [comparison](research/progress-images/baselines/1f7253cbeef7c9f24e3b.jpg)
- B872 · transfer/tactile-paving/segmented-comparison.jpg · [comparison](research/progress-images/baselines/b6c024614dee46679856.jpg)

</details>


## Evidence and source index

The sections below collect the project’s research references in one place. A citation can identify a dataset we generated from, an independent measurement, a method we tested, or something we investigated and declined to use. The linked study gives its role. Exact acquisition URLs, hashes and feature IDs for individual builds live in their machine-readable source manifests. Local previews under `build/` require the project checkout containing those generated files. [Global source code](worldblox/global_survey.py) · [Berkeley build provenance](build/service-replay-after/sources.json) · [Dependency versions](pyproject.toml)

### Experiment families

- Buildings and roofs — [global atlas heights](research/transfer/global-atlas-heights) · [global height prior](research/transfer/global-height-prior) · [storey height](research/transfer/storey-height) · [roof height fusion](research/transfer/roof-height-fusion) · [return roofs](research/transfer/return-roofs) · [roof creases](research/transfer/roof-creases) · [oakland roofs](research/transfer/oakland-roofs) · [rotterdam native](research/transfer/rotterdam-native) · [rotterdam](research/transfer/rotterdam) · [clock towers](research/transfer/clock-towers) · [greenhouses](research/transfer/greenhouses) · [grandstands](research/transfer/grandstands) · [open shelters](research/transfer/open-shelters) · [ifc exterior](research/transfer/ifc-exterior).
- Facades, materials and landmarks — [anchored facades](research/transfer/anchored-facades) · [blank facades](research/transfer/blank-facades) · [wall materials](research/transfer/wall-materials) · [walking facades](research/transfer/walking-facades) · [facade depth](research/transfer/facade-depth) · [facade selection](research/transfer/facade-selection) · [facade stereo](research/transfer/facade-stereo) · [facade view coverage](research/transfer/facade-view-coverage) · [commons building poses](research/transfer/commons-building-poses) · [dated elevations](research/transfer/dated-elevations) · [north wall](research/transfer/north-wall) · [front photo](research/transfer/front-photo) · [courtyard walls](research/transfer/courtyard-walls) · [giannini stereo](research/transfer/giannini-stereo) · [eth3d facade](research/transfer/eth3d-facade) · [eth3d openings](research/transfer/eth3d-openings) · [etrims windows](research/transfer/etrims-windows) · [window rows](research/transfer/window-rows) · [tokyo openings](research/transfer/tokyo-openings) · [kartaview poses](research/transfer/kartaview-poses) · [mapped colonnades](research/transfer/mapped-colonnades) · [mapped columns](research/transfer/mapped-columns) · [mapped skylights](research/transfer/mapped-skylights) · [mapped gates](research/transfer/mapped-gates).
- Ground, circulation and outdoor objects — [terrain resolution](research/transfer/terrain-resolution) · [terrace ground](research/transfer/terrace-ground) · [retaining walls](research/transfer/retaining-walls) · [bridge decks](research/transfer/bridge-decks) · [building passages](research/transfer/building-passages) · [entrance relief](research/transfer/entrance-relief) · [entrance routes](research/transfer/entrance-routes) · [junction elevations](research/transfer/junction-elevations) · [path junctions](research/transfer/path-junctions) · [paving material](research/transfer/paving-material) · [rack surfaces](research/transfer/rack-surfaces) · [sidewalk bands](research/transfer/sidewalk-bands) · [stair surfaces](research/transfer/stair-surfaces) · [swimming pools](research/transfer/swimming-pools) · [tactile paving](research/transfer/tactile-paving) · [walkway obstructions](research/transfer/walkway-obstructions) · [world feature inventory](research/transfer/world-feature-inventory).
- Worldwide source coverage — [global source audit](research/transfer/global-source-audit).

### Recorded references

The following index deduplicates the external Markdown references in the project plan, README, research notes and facade data notes. Each entry links the original source and one project record that cites it. The trial ledger contains the point-by-point comparisons for individual experiments.

<details>
<summary>Mapping, surveys and other project references (103)</summary>

- [SAM 2](https://ai.meta.com/research/publications/sam-2-segment-anything-in-images-and-videos/) · ai.meta.com · [project record](research/berkeley/automatic-openings/README.md)
- [Chiyoda city catalogue](https://api.plateauview.mlit.go.jp/datacatalog/citygml/13101) · api.plateauview.mlit.go.jp · [project record](research/transfer/tokyo-openings/README.md)
- [Osaka city catalogue](https://api.plateauview.mlit.go.jp/datacatalog/citygml/27100) · api.plateauview.mlit.go.jp · [project record](research/transfer/tokyo-openings/README.md)
- [ArborPro's collection report](https://arborprousa.com/our-clients/uc-berkeley/) · arborprousa.com · [project record](research/berkeley/campus-3d-sources.md)
- [AHN5 DSM, Het Waterschapshuis, CC BY](https://basisdata.nl/hwh-ahn/AHN5/03a_DSM_50cm/2023_R_37HN1.TIF) · basisdata.nl · [project record](research/transfer/rotterdam/README.md)
- [AHN4 DSM, CC0](https://basisdata.nl/hwh-ahn/ahn4/03a_DSM_0.5m/R_37HN1.zip) · basisdata.nl · [project record](research/transfer/rotterdam/README.md)
- [Building3D](https://building3d.ucalgary.ca/) · building3d.ucalgary.ca · [project record](research/transfer/global-height-prior/README.md)
- [Building3D](https://building3d.ucalgary.ca/benchmark.php) · building3d.ucalgary.ca · [project record](research/berkeley/source-assessment.md)
- [buildingSMART external-element definition](https://buildingsmart.or.kr/newsfile/ifc4_3/HTML/property/IsExternal.htm) · buildingsmart.or.kr · [project record](research/transfer/ifc-exterior/README.md)
- [Venue dimensions](https://calperformances.org/venue-rental/greek-theatre/) · calperformances.org · [project record](research/berkeley/measured-elevations/README.md)
- [2010 Bay survey](https://catalog.data.gov/dataset/2010-northern-san-francisco-bay-area-lidar-portions-of-alameda-contra-costa-marin-napa-san) · catalog.data.gov · [project record](research/berkeley/path-canopy/mosswood-protocol.md)
- [International 3D city model catalog](https://catalog.open3d.city/) · catalog.open3d.city · [project record](research/transfer/global-atlas-heights/README.md)
- [Efficient RANSAC for Point-Cloud Shape Detection](https://cg.informatik.uni-bonn.de/publications/schnabel-2007-efficient) · cg.informatik.uni-bonn.de · [project record](research/berkeley/giannini-planes/protocol.md)
- [CMP facades](https://cmp.felk.cvut.cz/~tylecr1/facade/) · cmp.felk.cvut.cz · [project record](research/transfer/etrims-windows/README.md)
- [Wang on finite-population confidence intervals](https://corescholar.libraries.wright.edu/math/299/) · corescholar.libraries.wright.edu · [project record](research/berkeley/refinement-routing/README.md)
- [Meta/WRI canopy height](https://datasets.wri.org/datasets/meta-tree-canopy-height) · datasets.wri.org · [project record](research/transfer/global-atlas-heights/README.md)
- [COLMAP multi-view stereo method](https://demuc.de/papers/schoenberger2016mvs.pdf) · demuc.de · [project record](research/berkeley/giannini-depth/README.md)
- [Google Map Tiles policies](https://developers.google.com/maps/documentation/tile/policies) · developers.google.com · [project record](research/berkeley/source-assessment.md)
- [Allston building history](https://divcowest.com/divcowest-buys-three-berkeley-complexes-for-combined-102mm/) · divcowest.com · [project record](research/TRIALS.md)
- [Dwinelle Navigator](https://dkess.me/dwinelle/) · dkess.me · [project record](research/transfer/courtyard-walls/README.md)
- [CGAL alpha shapes](https://doc.cgal.org/latest/Alpha_shapes_2/index.html) · doc.cgal.org · [project record](research/berkeley/giannini-planes/protocol.md)
- [Nerfstudio camera conventions](https://docs.nerf.studio/quickstart/data_conventions.html) · docs.nerf.studio · [project record](research/berkeley/giannini-openings/outcome.md)
- [Nerfstudio data documentation](https://docs.nerf.studio/quickstart/existing_dataset.html) · docs.nerf.studio · [project record](research/berkeley/giannini-views/independent-sources.md)
- [OGC CityGML terrain intersections](https://docs.ogc.org/is/20-010/20-010.html) · docs.ogc.org · [project record](research/berkeley/circulation-refinement/README.md)
- [Overture catalog and schema](https://docs.overturemaps.org/blog/2026/02/11/stac/) · docs.overturemaps.org · [project record](research/transfer/global-source-audit/README.md)
- [Overture](https://docs.overturemaps.org/guides/buildings/) · docs.overturemaps.org · [project record](research/berkeley/source-assessment.md)
- [Worldwide OSM extracts](https://download.geofabrik.de/) · download.geofabrik.de · [project record](PLAN.md)
- [Regional extracts](https://download.geofabrik.de/north-america/us/california/norcal.html) · download.geofabrik.de · [project record](research/berkeley/source-assessment.md)
- [Original file](https://drive.google.com/file/d/1UkjWXLN4qybq_a-j81FsTKghiXw39O8E/view) · drive.google.com · [project record](research/berkeley/giannini-views/independent-sources.md)
- [WorldCover](https://esa-worldcover.org/en/data-access) · esa-worldcover.org · [project record](research/berkeley/source-assessment.md)
- [California NAIP service](https://gis.wildlife.ca.gov/images/rest/services/Base_Remote_Sensing/NAIP_2022_4Band/ImageServer) · gis.wildlife.ca.gov · [project record](research/berkeley/campanile-views/README.md)
- [Hoppe et al., Mesh Optimization](https://hhoppe.com/proj/meshopt/) · hhoppe.com · [project record](research/berkeley/roof-residuals/README.md)
- [Hyperband](https://jmlr.org/papers/v18/16-558.html) · jmlr.org · [project record](research/berkeley/evaluator-budget/README.md)
- [Builder's project record](https://jsbuilders.com/the-durant/) · jsbuilders.com · [project record](research/berkeley/roof-residuals/README.md)
- [USGS coastal lidar project report](https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/laz/geoid18/1406/supplemental/usgs2010_SanFranBay_ProjectReport.pdf) · noaa-nos-coastal-lidar-pds.s3.amazonaws.com · [project record](research/berkeley/circulation-refinement/README.md)
- [NOAA 2025 Bay-Delta point-cloud index](https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/laz/geoid18/14673/index.html) · noaa-nos-coastal-lidar-pds.s3.amazonaws.com · [project record](research/berkeley/roof-residuals/README.md)
- [OpenRouter key](https://openrouter.ai/docs/api/api-reference/api-keys/create-keys) · openrouter.ai · [project record](PLAN.md)
- [Coastlines](https://osmdata.openstreetmap.de/data/land-polygons.html) · osmdata.openstreetmap.de · [project record](research/berkeley/source-assessment.md)
- [diverse batch selection](https://papers.nips.cc/paper_files/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html) · papers.nips.cc · [project record](PLAN.md)
- [PDAL spatial queries](https://pdal.io/en/latest/stages/readers.ept.html) · pdal.io · [project record](PLAN.md)
- [Gallup et al., real-time plane-sweeping stereo](https://people.inf.ethz.ch/marc.pollefeys/pubs/GallupCVPR07.pdf) · people.inf.ethz.ch · [project record](research/transfer/eth3d-openings/README.md)
- [Poly Haven](https://polyhaven.com/license) · polyhaven.com · [project record](research/berkeley/source-assessment.md)
- [Selective classification and the risk–coverage tradeoff](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) · proceedings.neurips.cc · [project record](research/transfer/rotterdam/README.md)
- [PROJ](https://proj.org/en/stable/operations/projections/aeqd.html) · proj.org · [project record](PLAN.md)
- [California four-band NAIP](https://publish.data.ca.gov/dataset/naip-2022-4-band-60cm-california) · publish.data.ca.gov · [project record](research/berkeley/campus-3d-sources.md)
- [Copernicus](https://registry.opendata.aws/copernicus-dem/) · registry.opendata.aws · [project record](research/berkeley/source-assessment.md)
- [Korhonen et al. on crown geometry from laser observations](https://researchportal.helsinki.fi/en/publications/estimation-of-tree-crown-volume-from-airborne-lidar-data-using-co/) · researchportal.helsinki.fi · [project record](research/berkeley/crown-fitting/README.md)
- [S2 indexing](https://s2geometry.io/devguide/s2cell_hierarchy.html) · s2geometry.io · [project record](PLAN.md)
- [USGS construction flight](https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json) · s3-us-west-2.amazonaws.com · [project record](research/berkeley/region-calibration/README.md)
- [Facilities Office drawings in symposium program](https://s3.amazonaws.com/media.guidebook.com/upload/BvIS3OELPrgeZBosGlgy1QNfdCKjbV3a3ZSJzmxY/mRpcRIh4jBdxbkp8DT62tYJVCb13QZnBzfNO.pdf#page=176) · s3.amazonaws.com · [project record](research/transfer/courtyard-walls/README.md)
- [Spatially partitioned mirror](https://source.coop/tge-labs/globalbuildingatlas-lod1) · source.coop · [project record](research/transfer/global-atlas-heights/README.md)
- [US collection metadata](https://storage.googleapis.com/city3d-stac/american-cities-3d/collection.json) · storage.googleapis.com · [project record](research/transfer/global-atlas-heights/README.md)
- [buildingSMART IFC](https://technical.buildingsmart.org/standards/ifc/) · technical.buildingsmart.org · [project record](research/transfer/ifc-exterior/README.md)
- [USGS product query](https://tnmaccess.nationalmap.gov/api/v1/products?datasets=Lidar%20Point%20Cloud%20%28LPC%29&bbox=-122.267,37.8681,-122.2492,37.8754&max=100&outputFormat=JSON) · tnmaccess.nationalmap.gov · [project record](research/berkeley/roof-residuals/README.md)
- [Trimesh](https://trimesh.org/) · trimesh.org · [project record](PLAN.md)
- [Mapped building conventions](https://wiki.openstreetmap.org/wiki/Key:building) · wiki.openstreetmap.org · [project record](research/berkeley/eave-edges/README.md)
- [OSM pattern definitions](https://wiki.openstreetmap.org/wiki/Key:crossing:markings) · wiki.openstreetmap.org · [project record](research/transfer/global-source-audit/README.md)
- [OSM tag semantics](https://wiki.openstreetmap.org/wiki/Key:handrail) · wiki.openstreetmap.org · [project record](research/transfer/global-source-audit/README.md)
- [OSM roof-level definition](https://wiki.openstreetmap.org/wiki/Key:roof:levels) · wiki.openstreetmap.org · [project record](research/TRIALS.md)
- [OSM definition](https://wiki.openstreetmap.org/wiki/Key:roof:orientation) · wiki.openstreetmap.org · [project record](research/TRIALS.md)
- [OSM start date](https://wiki.openstreetmap.org/wiki/Key:start_date) · wiki.openstreetmap.org · [project record](research/berkeley/roofer/campus-results.md)
- [OpenStreetMap steps](https://wiki.openstreetmap.org/wiki/Key:step_count) · wiki.openstreetmap.org · [project record](research/berkeley/circulation-refinement/README.md)
- [OSM tactile paving semantics](https://wiki.openstreetmap.org/wiki/Key:tactile_paving) · wiki.openstreetmap.org · [project record](research/transfer/world-feature-inventory/README.md)
- [OSM convention](https://wiki.openstreetmap.org/wiki/Tag:barrier%3Dretaining_wall) · wiki.openstreetmap.org · [project record](research/transfer/retaining-walls/README.md)
- [Mapped stair counts and width](https://wiki.openstreetmap.org/wiki/Tag:highway%3Dsteps) · wiki.openstreetmap.org · [project record](research/berkeley/route-profile-trials/protocol.md)
- [Rodriguez et al., primary paper](https://www-sop.inria.fr/reves/Basilic/2018/RBDD18/rodriguez2018exploitingrepetitionsforibr.pdf) · www-sop.inria.fr · [project record](research/transfer/facade-stereo/README.md)
- [AHN survey products and datum](https://www.ahn.nl/dataroom) · www.ahn.nl · [project record](research/terrain-fit/README.md)
- [Architectural Record, September 1919, printed p. 204, PDF p. 10](https://www.architecturalrecord.com/ext/resources/archives/backissues/1919-09.pdf#page=10) · www.architecturalrecord.com · [project record](research/berkeley/automatic-openings/README.md)
- [Contemporary exterior photograph, PDF p. 12](https://www.architecturalrecord.com/ext/resources/archives/backissues/1919-09.pdf#page=12) · www.architecturalrecord.com · [project record](research/berkeley/automatic-openings/README.md)
- [CityJSON](https://www.cityjson.org/) · www.cityjson.org · [project record](research/transfer/rotterdam/README.md)
- [CityJSON 2.0 specification](https://www.cityjson.org/specs/2.0.1/) · www.cityjson.org · [project record](research/transfer/rotterdam/README.md)
- [Garland and Heckbert](https://www.cs.cmu.edu/~garland/quadrics/quadrics.html) · www.cs.cmu.edu · [project record](research/transfer/facade-view-coverage/simplification-protocol.md)
- [Procedural facade work](https://www.cs.purdue.edu/cgvlab/papers/aliaga/eg18.pdf) · www.cs.purdue.edu · [project record](research/berkeley/source-assessment.md)
- [SIFT paper](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) · www.cs.ubc.ca · [project record](research/transfer/eth3d-openings/README.md)
- [Independent county flight and its point spacing](https://www.fisheries.noaa.gov/inport/item/49637) · www.fisheries.noaa.gov · [project record](research/berkeley/path-canopy/mosswood-protocol.md)
- [Earlier Oakland source](https://www.fisheries.noaa.gov/inport/item/50115) · www.fisheries.noaa.gov · [project record](research/berkeley/eave-edges/README.md)
- [Independent survey](https://www.fisheries.noaa.gov/inport/item/58957) · www.fisheries.noaa.gov · [project record](research/berkeley/campanile-views/README.md)
- [Source flight](https://www.fisheries.noaa.gov/inport/item/71712) · www.fisheries.noaa.gov · [project record](research/berkeley/automatic-openings/README.md)
- [NOAA 2023 record](https://www.fisheries.noaa.gov/inport/item/73386/full-list) · www.fisheries.noaa.gov · [project record](research/berkeley/roof-residuals/README.md)
- [Alameda work units](https://www.fisheries.noaa.gov/inport/item/79240) · www.fisheries.noaa.gov · [project record](research/berkeley/circulation-refinement/README.md)
- [PLATEAU](https://www.geospatial.jp/ckan/dataset/plateau-13101-chiyoda-ku-2025) · www.geospatial.jp · [project record](PLAN.md)
- [eTRIMS photos and license](https://www.ipb.uni-bonn.de/projects/etrims_db/index.html) · www.ipb.uni-bonn.de · [project record](research/transfer/etrims-windows/README.md)
- [Dataset technical report](https://www.ipb.uni-bonn.de/projects/etrims_db/publ/korc-forstner-tr09-etrims.pdf) · www.ipb.uni-bonn.de · [project record](research/transfer/etrims-windows/protocol.md)
- [Developer's record](https://www.landmarkproperties.com/property/the-standard-at-berkeley/) · www.landmarkproperties.com · [project record](research/berkeley/roof-residuals/README.md)
- [PLATEAU](https://www.mlit.go.jp/plateau/en/) · www.mlit.go.jp · [project record](research/berkeley/source-assessment.md)
- [ETOPO](https://www.ncei.noaa.gov/products/etopo-global-relief-model) · www.ncei.noaa.gov · [project record](research/berkeley/source-assessment.md)
- [Triangulation-based elevation fitting](https://www.nist.gov/publications/triangulation-based-l1-fitting-terrain-surfaces) · www.nist.gov · [project record](research/berkeley/constrained-ground-fit/README.md)
- [Official package release](https://www.npmjs.com/package/meshoptimizer/v/1.3.0) · www.npmjs.com · [project record](research/transfer/facade-view-coverage/README.md)
- [Oakland parks](https://www.oaklandca.gov/Community/Parks-Facilities/Parks) · www.oaklandca.gov · [project record](research/berkeley/circulation-refinement/README.md)
- [Park location](https://www.oaklandca.gov/Community/Parks-Facilities/Recreation-Centers/Mosswood-Recreation-Center) · www.oaklandca.gov · [project record](research/berkeley/path-canopy/mosswood-protocol.md)
- [OpenStreetMap attribution](https://www.openstreetmap.org/copyright) · www.openstreetmap.org · [project record](research/berkeley/region-calibration/README.md)
- [Berkeley selection](https://www.openstreetmap.org/export?bbox=-122.2670%2C37.8681%2C-122.2492%2C37.8754) · www.openstreetmap.org · [project record](PLAN.md)
- [Doe Memorial Library footprint](https://www.openstreetmap.org/relation/21101411) · www.openstreetmap.org · [project record](research/berkeley/campus-3d-sources.md)
- [Faculty Glade](https://www.openstreetmap.org/way/109190992) · www.openstreetmap.org · [project record](research/berkeley/campus-3d-sources.md)
- [Mapped footprint](https://www.openstreetmap.org/way/24024507) · www.openstreetmap.org · [project record](research/berkeley/campanile-views/README.md)
- [South Hall footprint](https://www.openstreetmap.org/way/24024509) · www.openstreetmap.org · [project record](research/berkeley/campus-3d-sources.md)
- [Memorial Glade](https://www.openstreetmap.org/way/24026037) · www.openstreetmap.org · [project record](research/berkeley/campus-3d-sources.md)
- [Müller et al., image-based procedural modeling of facades](https://www.research-collection.ethz.ch/entities/publication/fb0d651b-322a-4675-89d8-d028fcbd43ad) · www.research-collection.ethz.ch · [project record](research/transfer/tokyo-openings/README.md)
- [Bosché on scan support and CAD registration](https://www.research.ed.ac.uk/en/publications/automated-recognition-of-3d-cad-model-objects-in-laser-scans-and-/) · www.research.ed.ac.uk · [project record](research/transfer/ifc-exterior/README.md)
- [UC project elevation, page 7](https://www.ucop.edu/design-construction-services/design-matters/ucb_naval_archbldg.pdf#page=7) · www.ucop.edu · [project record](research/transfer/north-wall/README.md)
- [1915 period plate](https://www.usmodernist.org/AECA/AECA-1915-01.pdf#page=59) · www.usmodernist.org · [project record](research/berkeley/measured-elevations/README.md)
- [WorldCraft](https://www.worldcraft.gg/) · www.worldcraft.gg · [project record](research/berkeley/source-assessment.md)
- [journalism school's 2026 window renovation video](https://www.youtube.com/watch?v=KKEQOX1jqhE) · www.youtube.com · [project record](research/transfer/north-wall/README.md)

</details>

<details>
<summary>Software, pretrained models, 3D data and export formats (74)</summary>

- [single-building cross-check](https://api.3dbag.nl/collections/pand/items/NL.IMBAG.Pand.0599100000064286) · api.3dbag.nl · [project record](research/transfer/rotterdam/README.md)
- [Regional API query](https://api.3dbag.nl/collections/pand/items?bbox=90392,435903,90462,435953&limit=100) · api.3dbag.nl · [project record](research/transfer/rotterdam/README.md)
- [Public query](https://api.3dbag.nl/collections/pand/items?bbox=90400,436075,90490,436165&limit=100) · api.3dbag.nl · [project record](research/transfer/rotterdam-native/README.md)
- [COLMAP camera models](https://colmap.github.io/cameras.html) · colmap.github.io · [project record](research/berkeley/giannini-planes/protocol.md)
- [COLMAP file specification](https://colmap.github.io/format.html) · colmap.github.io · [project record](research/berkeley/campanile-views/README.md)
- [COLMAP](https://colmap.github.io/tutorial.html) · colmap.github.io · [project record](research/berkeley/hilgard/README.md)
- [Roblox mesh limits](https://create.roblox.com/docs/art/modeling/specifications) · create.roblox.com · [project record](research/berkeley/south-hall/README.md)
- [Roblox SurfaceAppearance](https://create.roblox.com/docs/art/modeling/surface-appearance) · create.roblox.com · [project record](research/berkeley/source-assessment.md)
- [Roblox Open Cloud key](https://create.roblox.com/docs/cloud/guides/usage-assets) · create.roblox.com · [project record](PLAN.md)
- [Roblox units](https://create.roblox.com/docs/physics/units) · create.roblox.com · [project record](research/berkeley/south-hall/README.md)
- [Studio importer](https://create.roblox.com/docs/studio/importer) · create.roblox.com · [project record](research/berkeley/south-hall/README.md)
- [3DBAG attribution and copyright](https://docs.3dbag.nl/en/copyright/) · docs.3dbag.nl · [project record](research/transfer/rotterdam/README.md)
- [3DBAG formats](https://docs.3dbag.nl/en/delivery/cityjson/) · docs.3dbag.nl · [project record](research/transfer/rotterdam/README.md)
- [3DBAG](https://docs.3dbag.nl/en/delivery/webservices/) · docs.3dbag.nl · [project record](research/berkeley/source-assessment.md)
- [3DBAG data model](https://docs.3dbag.nl/en/schema/concepts/) · docs.3dbag.nl · [project record](research/transfer/rotterdam/README.md)
- [IfcOpenShell tessellation, placements and materials](https://docs.ifcopenshell.org/ifcopenshell-python/geometry_processing.html) · docs.ifcopenshell.org · [project record](research/transfer/ifc-exterior/README.md)
- [geometry settings and units](https://docs.ifcopenshell.org/ifcopenshell/geometry_settings.html) · docs.ifcopenshell.org · [project record](research/transfer/ifc-exterior/README.md)
- [OpenCV feature homography](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html) · docs.opencv.org · [project record](worldblox/data/facades/README.md)
- [OpenCV camera poses](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) · docs.opencv.org · [project record](research/berkeley/source-assessment.md)
- [AHN4 source subtile metadata](https://geotiles.citg.tudelft.nl/AHN4_T/37HN1_06.txt) · geotiles.citg.tudelft.nl · [project record](research/transfer/rotterdam-native/README.md)
- [Original point tile](https://geotiles.citg.tudelft.nl/AHN5_T/37HN1_06.LAZ) · geotiles.citg.tudelft.nl · [project record](research/transfer/rotterdam-native/README.md)
- [AHN5 source subtile metadata](https://geotiles.citg.tudelft.nl/AHN5_T/37HN1_06.txt) · geotiles.citg.tudelft.nl · [project record](research/transfer/rotterdam-native/README.md)
- [Sheet 37HN1 acquisition index](https://geotiles.citg.tudelft.nl/tiles/html/37HN1.html) · geotiles.citg.tudelft.nl · [project record](research/transfer/rotterdam/README.md)
- [Roofer v1.0.0 settings](https://github.com/3DBAG/roofer/blob/v1.0.0/include/roofer/misc/select_pointcloud.hpp) · github.com · [project record](research/berkeley/roof-residuals/README.md)
- [Roofer's footprint change calculation](https://github.com/3DBAG/roofer/blob/v1.0.0/src/extra/misc/PointcloudRasteriser.cpp) · github.com · [project record](research/berkeley/roof-residuals/README.md)
- [Roofer release v1.0.0](https://github.com/3DBAG/roofer/releases/tag/v1.0.0) · github.com · [project record](research/berkeley/roofer/README.md)
- [Native implementation](https://github.com/3DBAG/roofer/tree/v1.0.0) · github.com · [project record](research/berkeley/roofer/campus-results.md)
- [Grounding DINO authors' implementation](https://github.com/IDEA-Research/GroundingDINO) · github.com · [project record](research/berkeley/giannini-openings/outcome.md)
- [Khronos validator](https://github.com/KhronosGroup/glTF-Validator) · github.com · [project record](research/transfer/ifc-exterior/README.md)
- [Published API](https://github.com/Project-PLATEAU/skills/blob/main/skills/plateau-api/references/citygml-apis.md) · github.com · [project record](research/transfer/tokyo-openings/README.md)
- [RWTH dataset and processing methods](https://github.com/RWTH-E3D/DigitalHub) · github.com · [project record](research/transfer/ifc-exterior/README.md)
- [MIT license](https://github.com/RWTH-E3D/DigitalHub/blob/36565d529b4dadeca625de2b793d7e16700171e9/LICENSE) · github.com · [project record](research/transfer/ifc-exterior/README.md)
- [boundary model](https://github.com/RWTH-E3D/DigitalHub/blob/36565d529b4dadeca625de2b793d7e16700171e9/Version_1/FM_ARC_DigitalHub_with_SB_v1.ifc) · github.com · [project record](research/transfer/ifc-exterior/README.md)
- [architecture](https://github.com/RWTH-E3D/DigitalHub/blob/36565d529b4dadeca625de2b793d7e16700171e9/Version_2/DigitalHub_FM-ARC_v2.ifc) · github.com · [project record](research/transfer/ifc-exterior/README.md)
- [authors' implementation](https://github.com/RWTH-E3D/IFC2SB) · github.com · [project record](research/transfer/ifc-exterior/README.md)
- [Arnis Roblox](https://github.com/adpena/arnis-roblox) · github.com · [project record](research/berkeley/source-assessment.md)
- [Arnis wall generator](https://github.com/adpena/arnis-roblox/blob/ff7984f990336da1d9f303d54b3f2e223bfdab35/rust/crates/arbx_roblox_export/src/wall_surface.rs) · github.com · [project record](PLAN.md)
- [`ff7984f990336da1d9f303d54b3f2e223bfdab35`](https://github.com/adpena/arnis-roblox/tree/ff7984f990336da1d9f303d54b3f2e223bfdab35) · github.com · [project record](research/berkeley/arnis-run.md)
- [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) · github.com · [project record](research/berkeley/source-assessment.md)
- [Evaluator with artifacts](https://github.com/algorithmicsuperintelligence/openevolve/blob/c888f9b4c8505d3694a1ca8907b5fcbeb1e1bdb7/examples/circle_packing_with_artifacts/evaluator.py) · github.com · [project record](PLAN.md)
- [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve/tree/c888f9b4c8505d3694a1ca8907b5fcbeb1e1bdb7) · github.com · [project record](README.md)
- [Walked data and ODbL license](https://github.com/dkess/dwinelle-mapdata) · github.com · [project record](research/transfer/courtyard-walls/README.md)
- [Coordinate and timestamp construction](https://github.com/dkess/dwinelle-tools/blob/master/video/utils.py) · github.com · [project record](research/transfer/courtyard-walls/README.md)
- [SAM 2](https://github.com/facebookresearch/sam2) · github.com · [project record](research/berkeley/source-assessment.md)
- [3DEP coverage catalog](https://github.com/hobuinc/usgs-lidar/blob/master/boundaries/resources.geojson) · github.com · [project record](research/berkeley/path-canopy/mosswood-protocol.md)
- [3DEP EPT coverage index](https://github.com/hobuinc/usgs-lidar/tree/master/boundaries) · github.com · [project record](research/berkeley/circulation-refinement/README.md)
- [Project release](https://github.com/jingweim/campanile-data) · github.com · [project record](research/berkeley/campanile-views/README.md)
- [License request](https://github.com/jingweim/campanile-data/issues/1) · github.com · [project record](research/berkeley/campanile-views/README.md)
- [Historical tree](https://github.com/jingweim/campanile-data/tree/572aadac799f2ed3b05f5a9aeb2e8e9abb7da908) · github.com · [project record](research/berkeley/campanile-views/README.md)
- [Authors’ downloader at reviewed revision](https://github.com/nerfstudio-project/nerfstudio/blob/50e0e3c70c775e89333256213363badbf074f29d/nerfstudio/scripts/downloads/download_data.py#L94-L132) · github.com · [project record](research/berkeley/giannini-views/independent-sources.md)
- [Original Nerfstudio collection](https://github.com/nerfstudio-project/nerfstudio/blob/main/nerfstudio/scripts/downloads/download_data.py) · github.com · [project record](research/berkeley/giannini-views/README.md)
- [SAHI](https://github.com/obss/sahi) · github.com · [project record](research/transfer/etrims-windows/README.md)
- [Inspected design IFC](https://github.com/openBIMstandards/Archive-DataSetSchependomlaan/blob/e6971d897b60f04ea28b4e3f2acf80d05f269197/Design%20model%20IFC/IFC%20Schependomlaan.ifc) · github.com · [project record](research/region-to-roblox.md)
- [Dataset license](https://github.com/openBIMstandards/Archive-DataSetSchependomlaan/blob/e6971d897b60f04ea28b4e3f2acf80d05f269197/LICENSE.MD) · github.com · [project record](research/region-to-roblox.md)
- [Archived construction scan](https://github.com/openBIMstandards/Archive-DataSetSchependomlaan/blob/e6971d897b60f04ea28b4e3f2acf80d05f269197/Point%20Clouds/Week%2030/LAS/De%20Schepen%20week%2030_t.las) · github.com · [project record](research/transfer/ifc-exterior/README.md)
- [Original project and roles](https://github.com/openBIMstandards/Archive-DataSetSchependomlaan/blob/e6971d897b60f04ea28b4e3f2acf80d05f269197/README-old.md) · github.com · [project record](research/region-to-roblox.md)
- [City3D](https://github.com/tudelft3d/City3D) · github.com · [project record](PLAN.md)
- [official City3D source](https://github.com/tudelft3d/City3D/tree/4e91afb85b7678ea34d6c1346e42f91264b42ba0) · github.com · [project record](research/berkeley/city3d-run.md)
- [meshoptimizer](https://github.com/zeux/meshoptimizer) · github.com · [project record](research/transfer/facade-view-coverage/simplification-protocol.md)
- [Dataset](https://github.com/zhu-xlab/GlobalBuildingAtlas) · github.com · [project record](research/TRIALS.md)
- [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) · huggingface.co · [project record](worldblox/data/facades/README.md)
- [Pinned model](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) · huggingface.co · [project record](research/berkeley/measured-elevations/layout.md)
- [Hugging Face benchmark access](https://huggingface.co/datasets/Building3D/Building3D) · huggingface.co · [project record](PLAN.md)
- [Dated mirror revision with license](https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/blob/6a638951a007c8b47eb8a0301d48b04d18e955cf/nerfstudio/LICENSE) · huggingface.co · [project record](research/berkeley/giannini-views/independent-sources.md)
- [Scene ZIP at that revision](https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/blob/6a638951a007c8b47eb8a0301d48b04d18e955cf/nerfstudio/giannini-hall.zip) · huggingface.co · [project record](research/berkeley/giannini-views/independent-sources.md)
- [Dataset card at the acquisition revision](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/blob/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/README.md) · huggingface.co · [project record](research/berkeley/giannini-views/independent-sources.md)
- [Original frame](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/resolve/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/giannini-hall/images_2/frame_00042.jpeg) · huggingface.co · [project record](research/berkeley/giannini-portal-budget/fresh-camera.md)
- [Pinned dataset and camera files](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/giannini-hall) · huggingface.co · [project record](research/berkeley/giannini-openings/outcome.md)
- [Original source camera solution](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/giannini-hall/colmap/sparse/0) · huggingface.co · [project record](research/berkeley/giannini-portal-budget/README.md)
- [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-tiny) · huggingface.co · [project record](worldblox/data/facades/README.md)
- [Upstream input requirements](https://innovation.3dbag.nl/roofer/data_requirements.html) · innovation.3dbag.nl · [project record](research/berkeley/roofer/README.md)
- [Native Roofer model assumptions](https://innovation.3dbag.nl/roofer/reconstruct_params.html) · innovation.3dbag.nl · [project record](research/berkeley/eave-edges/README.md)
- [glTF 2.0 vertex colors](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#meshes) · registry.khronos.org · [project record](research/berkeley/visual-review.md)
- [TUM transportation and terrain guide](https://tum-gis.github.io/road2citygml3/guideline/guideline.html) · tum-gis.github.io · [project record](research/berkeley/circulation-refinement/README.md)

</details>

<details>
<summary>Photographs, camera datasets and reuse information (32)</summary>

- [332129043](https://api.kartaview.org/2.0/photo/332129043) · api.kartaview.org · [project record](research/transfer/north-wall/README.md)
- [332129045](https://api.kartaview.org/2.0/photo/332129045) · api.kartaview.org · [project record](research/transfer/north-wall/README.md)
- [Direct Donner anchor](https://api.kartaview.org/2.0/photo/332130133) · api.kartaview.org · [project record](research/berkeley/kartaview-facades/README.md)
- [Direct Delta anchor](https://api.kartaview.org/2.0/photo/556857582) · api.kartaview.org · [project record](research/berkeley/kartaview-facades/README.md)
- [Panoramax query](https://api.panoramax.xyz/api/search?bbox=-122.267,37.8681,-122.2492,37.8754&limit=100) · api.panoramax.xyz · [project record](research/berkeley/source-assessment.md)
- [Gabriel Classon's May 2022 tower photograph](https://commons.wikimedia.org/wiki/File:Evans_Hall_from_Sather_Tower_(52081220749) · commons.wikimedia.org · [project record](research/transfer/front-photo/README.md)
- [Evans hall 2.jpg by Mizzlbrd](https://commons.wikimedia.org/wiki/File:Evans_hall_2.jpg) · commons.wikimedia.org · [project record](research/transfer/front-photo/README.md)
- [Exterior of the Valley Life Sciences Building](https://commons.wikimedia.org/wiki/File:Exterior_of_the_Valley_Life_Sciences_Building_dllu.jpg) · commons.wikimedia.org · [project record](research/transfer/front-photo/README.md)
- [Haviland entrance](https://commons.wikimedia.org/wiki/File:Haviland_Hall_main_entrance.JPG) · commons.wikimedia.org · [project record](research/berkeley/source-assessment.md)
- [2009 CC BY-SA photo](https://commons.wikimedia.org/wiki/File:Hearst_Greek_Theatre_(Berkeley,_CA) · commons.wikimedia.org · [project record](research/berkeley/measured-elevations/README.md)
- [Stone panel photo 15](https://commons.wikimedia.org/wiki/File:Hilgard_Hall-15.jpg) · commons.wikimedia.org · [project record](research/berkeley/automatic-openings/README.md)
- [Hilgard photo 3, Almonroth, CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Hilgard_Hall-3.jpg) · commons.wikimedia.org · [project record](research/berkeley/automatic-openings/README.md)
- [Photo 4](https://commons.wikimedia.org/wiki/File:Hilgard_Hall-4.jpg) · commons.wikimedia.org · [project record](research/berkeley/automatic-openings/README.md)
- [2007 public-domain image](https://commons.wikimedia.org/wiki/File:MooreGreekTheaterUCBerkeley.JPG) · commons.wikimedia.org · [project record](research/berkeley/measured-elevations/README.md)
- [North Gate Hall (Berkeley, CA), 26 April 2009](https://commons.wikimedia.org/wiki/File:North_Gate_Hall_(Berkeley,_CA) · commons.wikimedia.org · [project record](research/transfer/north-wall/README.md)
- [CC0 2013 east view A](https://commons.wikimedia.org/wiki/File:South_Hall_-_University_of_California,_Berkeley_-_DSC04885.JPG) · commons.wikimedia.org · [project record](research/berkeley/south-hall-roof/README.md)
- [CC0 2013 east view B](https://commons.wikimedia.org/wiki/File:South_Hall_-_University_of_California,_Berkeley_-_DSC04888.JPG) · commons.wikimedia.org · [project record](research/berkeley/south-hall-roof/README.md)
- [2018 reference, HOUYIMIN, CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:South_Hall_at_UC_Berkeley.jpg) · commons.wikimedia.org · [project record](research/berkeley/automatic-openings/README.md)
- [License terms](https://creativecommons.org/licenses/by-nc-sa/4.0/) · creativecommons.org · [project record](research/transfer/giannini-stereo/README.md)
- [License](https://creativecommons.org/licenses/by-sa/3.0/) · creativecommons.org · [project record](research/berkeley/automatic-openings/README.md)
- [License](https://creativecommons.org/licenses/by-sa/4.0/) · creativecommons.org · [project record](research/berkeley/south-hall/photo-evaluation.md)
- [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · creativecommons.org · [project record](research/transfer/front-photo/README.md)
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · creativecommons.org · [project record](research/transfer/rotterdam/README.md)
- [Mapillary imagery access](https://help.mapillary.com/hc/en-us/articles/360010234680-Accessing-imagery-and-data-through-the-Mapillary-API) · help.mapillary.com · [project record](research/berkeley/source-assessment.md)
- [KartaView photo API](https://kartaview.org/doc/photos) · kartaview.org · [project record](research/berkeley/kartaview-facades/README.md)
- [Source terms](https://kartaview.org/terms) · kartaview.org · [project record](research/berkeley/kartaview-facades/README.md)
- [Dataset, citation and license](https://www.eth3d.net/) · www.eth3d.net · [project record](research/transfer/eth3d-facade/README.md)
- [evaluation laser archive](https://www.eth3d.net/data/facade_dslr_scan_eval.7z) · www.eth3d.net · [project record](research/transfer/eth3d-facade/README.md)
- [undistorted JPEG archive](https://www.eth3d.net/data/facade_dslr_undistorted.7z) · www.eth3d.net · [project record](research/transfer/eth3d-facade/README.md)
- [Benchmark paper](https://www.eth3d.net/data/schoeps2017cvpr.pdf) · www.eth3d.net · [project record](research/transfer/eth3d-facade/README.md)
- [Official benchmark and data terms](https://www.eth3d.net/datasets) · www.eth3d.net · [project record](research/transfer/eth3d-facade/PROTOCOL.md)
- [Calibration documentation](https://www.eth3d.net/documentation) · www.eth3d.net · [project record](research/transfer/eth3d-facade/README.md)

</details>

<details>
<summary>Berkeley survey, architectural and historical references (74)</summary>

- [Courtyard photograph context](https://alumni.berkeley.edu/golden-bear-love-stories-academic-edition/) · alumni.berkeley.edu · [project record](research/transfer/courtyard-walls/README.md)
- [Authors’ acquisition description](https://bair.berkeley.edu/blog/2021/11/03/recon/) · bair.berkeley.edu · [project record](research/berkeley/source-assessment.md)
- [City annual report](https://berkeleyca.gov/sites/default/files/documents/annual-comprehensive-financial-report-fy2023.pdf) · berkeleyca.gov · [project record](research/berkeley/roof-residuals/README.md)
- [Bancroft](https://capitalstrategies.berkeley.edu/bancroft-parking) · capitalstrategies.berkeley.edu · [project record](research/berkeley/roofer/campus-results.md)
- [Gateway timeline](https://capitalstrategies.berkeley.edu/gateway) · capitalstrategies.berkeley.edu · [project record](research/berkeley/roofer/campus-results.md)
- [Berkeley retrofit record](https://capitalstrategies.berkeley.edu/giannini-hall-seismic-safety-corrections) · capitalstrategies.berkeley.edu · [project record](research/berkeley/giannini-views/independent-sources.md)
- [UC report, building dimensions on p. 1](https://capitalstrategies.berkeley.edu/sites/default/files/1376_hilgard_hall_-_asce41-17_tier_1_12-27-18.pdf#page=1) · capitalstrategies.berkeley.edu · [project record](research/berkeley/automatic-openings/README.md)
- [Gateway project description](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum1-gatewaynewacademicbuilding-final_withappendices.pdf) · capitalstrategies.berkeley.edu · [project record](research/berkeley/roofer/campus-results.md)
- [Greek Theatre report and reproduced sheets](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum5-greek-theatre-final-with-appendices-locked.pdf) · capitalstrategies.berkeley.edu · [project record](research/region-to-roblox.md)
- [Built condition](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum5-greek-theatre-final-with-appendices-locked.pdf#page=166) · capitalstrategies.berkeley.edu · [project record](research/berkeley/measured-elevations/README.md)
- [Greek drawings](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum5-greek-theatre-final-with-appendices-locked.pdf#page=308) · capitalstrategies.berkeley.edu · [project record](research/berkeley/measured-elevations/layout.md)
- [Drawing](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum5-greek-theatre-final-with-appendices-locked.pdf#page=312) · capitalstrategies.berkeley.edu · [project record](research/berkeley/measured-elevations/README.md)
- [2020 exterior refurbishment](https://capitalstrategies.berkeley.edu/south-hall) · capitalstrategies.berkeley.edu · [project record](research/berkeley/south-hall-roof/README.md)
- [Demolition record](https://capitalstrategies.berkeley.edu/tolman-hall-demolition) · capitalstrategies.berkeley.edu · [project record](research/berkeley/roof-residuals/README.md)
- [Undergraduate Academic Building](https://capitalstrategies.berkeley.edu/undergraduate-academic-building) · capitalstrategies.berkeley.edu · [project record](research/berkeley/roofer/campus-results.md)
- [Sheet 11 TIFF](https://cdn.loc.gov/master/pnp/habshaer/la/la0500/la0503/sheet/00011a.tif) · cdn.loc.gov · [project record](research/berkeley/measured-elevations/third-building/README.md)
- [Sheet 12 TIFF](https://cdn.loc.gov/master/pnp/habshaer/la/la0500/la0503/sheet/00012a.tif) · cdn.loc.gov · [project record](research/berkeley/measured-elevations/third-building/README.md)
- [UC construction timeline](https://cdss.berkeley.edu/news/cdss-celebrates-major-milestone-new-gateway-building-construction) · cdss.berkeley.edu · [project record](research/berkeley/roof-residuals/README.md)
- [Environmental Design Archives access and rights](https://ced.berkeley.edu/research_design/environmental-design-archives) · ced.berkeley.edu · [project record](research/region-to-roblox.md)
- [Archived west elevation, p. 14](https://cshe.berkeley.edu/sites/default/files/chronicle_number_1_copy.pdf#page=14) · cshe.berkeley.edu · [project record](research/berkeley/south-hall-roof/README.md)
- [UC Berkeley accessibility record](https://dac.berkeley.edu/wayfinding/campus-buildings/giannini-hall) · dac.berkeley.edu · [project record](research/berkeley/giannini-views/independent-sources.md)
- [UC Berkeley's labeled photograph](https://dac.berkeley.edu/wayfinding/campus-buildings/hilgard-hall) · dac.berkeley.edu · [project record](research/berkeley/automatic-openings/README.md)
- [Campus survey, PDF pp. 35–39](https://digicoll.lib.berkeley.edu/record/265185/files/berkeley_space_plan_v2_5.pdf#page=35) · digicoll.lib.berkeley.edu · [project record](research/berkeley/giannini-views/independent-sources.md)
- [First-floor plan](https://digicoll.lib.berkeley.edu/record/265185/files/berkeley_space_plan_v2_5.pdf#page=37) · digicoll.lib.berkeley.edu · [project record](research/berkeley/giannini-views/independent-sources.md)
- [UC Berkeley GIS and exterior drawing archive](https://facilities.berkeley.edu/operating-units/fs-information-technology/gis-mapping-and-drawing) · facilities.berkeley.edu · [project record](research/berkeley/automatic-openings/README.md)
- [Floor-plan coverage](https://facilities.berkeley.edu/operating-units/fs-information-technology/gis-mapping-and-drawing/building-floor-plans) · facilities.berkeley.edu · [project record](research/region-to-roblox.md)
- [Drawings requests](https://facilities.berkeley.edu/requesting-campus-building-drawings) · facilities.berkeley.edu · [project record](research/berkeley/source-assessment.md)
- [City layer and capture method](https://gis.cityofberkeley.info/arcgis3/rest/services/PublicWorks/PubWorks/MapServer/34) · gis.cityofberkeley.info · [project record](research/berkeley/automatic-openings/README.md)
- [City field inventory](https://gis.cityofberkeley.info/arcgis3/rest/services/PublicWorks/PubWorks/MapServer/9) · gis.cityofberkeley.info · [project record](research/berkeley/path-canopy/README.md)
- [Department of History room guide link](https://history.berkeley.edu/history-department-spaces-room-request-form) · history.berkeley.edu · [project record](research/transfer/courtyard-walls/README.md)
- [Berkeley Life courtyard photo and context](https://life.berkeley.edu/hidden-study-spots/) · life.berkeley.edu · [project record](research/transfer/courtyard-walls/README.md)
- [University floor plan](https://linguistics.berkeley.edu/bls/previous_programs/bls38_program.pdf#page=9) · linguistics.berkeley.edu · [project record](research/transfer/courtyard-walls/README.md)
- [Berkeley's restoration account](https://news.berkeley.edu/2021/03/01/spring-semester-2021-pandemic-era-berkeley-in-40-photos/) · news.berkeley.edu · [project record](research/berkeley/south-hall/README.md)
- [UC Berkeley construction chronology](https://news.berkeley.edu/2026/08/19/in-the-heart-of-campus-a-new-hub-opens-for-undergraduate-education/) · news.berkeley.edu · [project record](research/TRIALS.md)
- [Berkeley engineering archive](https://nisee.berkeley.edu/elibrary/getpkg?id=CR050008) · nisee.berkeley.edu · [project record](research/berkeley/south-hall/README.md)
- [National Register nomination, PDF p. 23](https://npgallery.nps.gov/NRHP/GetAsset/f57a5eaf-5772-449f-8f05-0252c204b52c#page=23) · npgallery.nps.gov · [project record](research/berkeley/giannini-views/independent-sources.md)
- [National Register nomination](https://npgallery.nps.gov/NRHP/GetAsset/f57a5eaf-5772-449f-8f05-0252c204b52c#page=5) · npgallery.nps.gov · [project record](research/transfer/north-wall/README.md)
- [University building access description](https://odac.berkeley.edu/wayfinding/campus-buildings/dwinelle-hall) · odac.berkeley.edu · [project record](research/transfer/courtyard-walls/README.md)
- [Berkeley accessibility guide](https://odac.berkeley.edu/wayfinding/campus-buildings/south-hall) · odac.berkeley.edu · [project record](research/berkeley/south-hall/README.md)
- [PEER report, page 104](https://peer.berkeley.edu/sites/default/files/webr_peer-601_m._comerio_s._tobriner_and_a._fehrenkamp.pdf#page=104) · peer.berkeley.edu · [project record](research/transfer/north-wall/README.md)
- [Naikal, Yang and Sastry, Fusion 2010](https://people.eecs.berkeley.edu/~yang/paper/YangA_Fusion2010.pdf) · people.eecs.berkeley.edu · [project record](research/berkeley/citric-views/README.md)
- [Original BMW archive](https://people.eecs.berkeley.edu/~yang/software/CITRIC/BMW.zip) · people.eecs.berkeley.edu · [project record](research/berkeley/citric-views/README.md)
- [Author dataset page](https://people.eecs.berkeley.edu/~yang/software/CITRIC/index.html) · people.eecs.berkeley.edu · [project record](research/berkeley/citric-views/README.md)
- [RECON collection and helper](https://rail.eecs.berkeley.edu/datasets/recon-navigation/) · rail.eecs.berkeley.edu · [project record](research/berkeley/source-assessment.md)
- [ROAR map and distribution terms](https://roar.berkeley.edu/berkeley-major-map/) · roar.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [Sather Gate scan](https://sketchfab.com/3d-models/sather-gate-berkeley-california-533cb86e14234947a9acb53f6ddeab48) · sketchfab.com · [project record](research/berkeley/source-assessment.md)
- [Campus Tree Inventory](https://tgif.berkeley.edu/campus-tree-inventory) · tgif.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [University tower height](https://visit.berkeley.edu/campus-attractions/campanile) · visit.berkeley.edu · [project record](research/berkeley/campanile-views/README.md)
- [UC Berkeley clock description](https://visit.berkeley.edu/campus-attractions/campanile-sather-tower/history-campanile/clocks) · visit.berkeley.edu · [project record](research/TRIALS.md)
- [Visitor Services](https://visit.berkeley.edu/news/best-underground-spots-campus) · visit.berkeley.edu · [project record](research/transfer/courtyard-walls/README.md)
- [OpenARK Atlas](https://vivecenter.berkeley.edu/research1/openark-atlas/) · vivecenter.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [Secord and Zakhor Berkeley survey description](https://www-video.eecs.berkeley.edu/papers/JSecord2/grsl.pdf) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [Ding, Lyngbaek and Zakhor camera-registration paper](https://www-video.eecs.berkeley.edu/papers/ding/cvpr-2008.pdf) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [VIP indoor datasets](https://www-video.eecs.berkeley.edu/research/indoor/) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [Ground acquisition and downtown extent](https://www-video.eecs.berkeley.edu/~avz/3d/3d.html) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [Authors' KMZ archive](https://www-video.eecs.berkeley.edu/~avz/DowntownResidentialCampus.kmz) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [VIP Lab model catalogue](https://www-video.eecs.berkeley.edu/~avz/aironly.htm) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [C3](https://www-video.eecs.berkeley.edu/~avz/c3_automatic.zip) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [C4](https://www-video.eecs.berkeley.edu/~avz/c4_automatic.zip) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [C5](https://www-video.eecs.berkeley.edu/~avz/c5_automatic.zip) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [C6](https://www-video.eecs.berkeley.edu/~avz/c6_automatic.zip) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [C7](https://www-video.eecs.berkeley.edu/~avz/c7_automatic.zip) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [C8](https://www-video.eecs.berkeley.edu/~avz/c8_automatic.zip) · www-video.eecs.berkeley.edu · [project record](research/berkeley/campus-3d-sources.md)
- [University campus map](https://www.berkeley.edu/map/south-hall/) · www.berkeley.edu · [project record](research/berkeley/visual-review.md)
- [Architectural description](https://www.ischool.berkeley.edu/about/southhall) · www.ischool.berkeley.edu · [project record](research/berkeley/south-hall-roof/README.md)
- [LOC inventory](https://www.loc.gov/collections/historic-american-buildings-landscapes-and-engineering-records/?fa=location:california%7Clocation:berkeley) · www.loc.gov · [project record](research/berkeley/measured-elevations/README.md)
- [1906 LOC image and rights](https://www.loc.gov/item/2007663412/) · www.loc.gov · [project record](research/berkeley/measured-elevations/README.md)
- [HABS LA-1362 catalog](https://www.loc.gov/item/la0503/) · www.loc.gov · [project record](research/berkeley/measured-elevations/third-building/README.md)
- [Library of Congress survey record](https://www.loc.gov/pictures/item/ca3690/) · www.loc.gov · [project record](research/region-to-roblox.md)
- [North HABS elevation](https://www.loc.gov/resource/hhh.ca0124.sheet/?sp=5) · www.loc.gov · [project record](research/berkeley/measured-elevations/layout.md)
- [East HABS elevation](https://www.loc.gov/resource/hhh.ca0124.sheet/?sp=6) · www.loc.gov · [project record](research/berkeley/measured-elevations/layout.md)
- [New sheet](https://www.loc.gov/resource/hhh.la0503.sheet/?sp=11) · www.loc.gov · [project record](research/berkeley/measured-elevations/third-building/guarded/PROTOCOL.md)
- [Measured drawing and rights](https://www.loc.gov/resource/hhh.la0503.sheet/?sp=12) · www.loc.gov · [project record](research/berkeley/measured-elevations/third-building/PROTOCOL.md)
- [HABS collection rights](https://www.loc.gov/rr/print/res/114_habs.html) · www.loc.gov · [project record](research/berkeley/measured-elevations/layout.md)

</details>

<details>
<summary>Papers, datasets and published methods (22)</summary>

- [Core-set selection inspiration](https://arxiv.org/abs/1708.00489) · arxiv.org · [project record](research/berkeley/roofer/learning-protocol.md)
- [City3D geometric reconstruction](https://arxiv.org/abs/2201.10276) · arxiv.org · [project record](research/transfer/world-feature-inventory/README.md)
- [Slicing-aided inference](https://arxiv.org/abs/2202.06934) · arxiv.org · [project record](research/berkeley/automatic-openings/README.md)
- [Grounding DINO](https://arxiv.org/abs/2303.05499) · arxiv.org · [project record](research/berkeley/automatic-openings/README.md)
- [Airborne crown-envelope study](https://doi.org/10.1080/01431161.2013.817715) · doi.org · [project record](research/berkeley/crown-volume/README.md)
- [Collins, CVPR 1996](https://doi.org/10.1109/CVPR.1996.517097) · doi.org · [project record](research/transfer/eth3d-openings/README.md)
- [Related individual crown delineation](https://doi.org/10.1111/2041-210X.12575) · doi.org · [project record](research/berkeley/path-canopy/README.md)
- [Huber, Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732) · doi.org · [project record](research/berkeley/roof-residuals/README.md)
- [automated reconstruction method](https://doi.org/10.14358/PERS.21-00032R2) · doi.org · [project record](research/transfer/rotterdam/README.md)
- [IFC2SB algorithm paper](https://doi.org/10.26868/25222708.2021.30156) · doi.org · [project record](research/transfer/ifc-exterior/README.md)
- [Sliced laser crown geometry](https://doi.org/10.3390/rs11060623) · doi.org · [project record](research/berkeley/crown-volume/README.md)
- [Paper](https://essd.copernicus.org/articles/17/6647/2025/) · essd.copernicus.org · [project record](research/transfer/global-atlas-heights/README.md)
- [GlobalBuildingAtlas paper](https://essd.copernicus.org/articles/17/6647/2025/index.html) · essd.copernicus.org · [project record](research/transfer/global-height-prior/README.md)
- [Window geometry in oblique airborne measurements](https://isprs-annals.copernicus.org/articles/II-3-W3/91/2013/isprsannals-II-3-W3-91-2013.html) · isprs-annals.copernicus.org · [project record](research/transfer/facade-view-coverage/relief-protocol.md)
- [Nationwide reconstruction quality assessment](https://isprs-archives.copernicus.org/articles/XLVI-4-W4-2021/17/2021/) · isprs-archives.copernicus.org · [project record](research/berkeley/roof-residuals/README.md)
- [Primary line-mapping paper](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_3D_Line_Mapping_Revisited_CVPR_2023_paper.html) · openaccess.thecvf.com · [project record](research/transfer/facade-stereo/README.md)
- [Scan2LoD3 physical visibility](https://openaccess.thecvf.com/content/CVPR2023W/PCV/papers/Wysocki_Scan2LoD3_Reconstructing_Semantic_3D_Building_Models_at_LoD3_Using_Ray_CVPRW_2023_paper.pdf) · openaccess.thecvf.com · [project record](research/transfer/facade-view-coverage/fill-protocol.md)
- [Adaptive Feeding](https://openaccess.thecvf.com/content_ICCV_2017/papers/Zhou_Adaptive_Feeding_Achieving_ICCV_2017_paper.pdf) · openaccess.thecvf.com · [project record](research/transfer/etrims-windows/README.md)
- [ETH3D benchmark paper](https://openaccess.thecvf.com/content_cvpr_2017/papers/Schops_A_Multi-View_Stereo_CVPR_2017_paper.pdf) · openaccess.thecvf.com · [project record](research/transfer/eth3d-openings/README.md)
- [Building facades from laser and images](https://www.mdpi.com/1424-8220/9/6/4525) · www.mdpi.com · [project record](research/transfer/facade-view-coverage/relief-protocol.md)
- [Airborne roof outline uncertainty](https://www.mdpi.com/2072-4292/11/14/1727) · www.mdpi.com · [project record](research/berkeley/eave-edges/README.md)
- [Band-based roof contour research](https://www.mdpi.com/2072-4292/16/1/190) · www.mdpi.com · [project record](research/berkeley/eave-edges/README.md)

</details>
