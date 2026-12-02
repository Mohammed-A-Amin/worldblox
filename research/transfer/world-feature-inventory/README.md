# World feature coverage

Worldblox generates the static exterior of a bounding box in metres. Berkeley is its first full campus. The same inventory and mesh checks run on another selection without changing the feature rules. Source coverage, reconstruction support and real-world accuracy are separate quantities.

## What a region contains

Run audit.py from the repository root with the project environment and set `PYTHONPATH=.` for the invocation. The script reads the SHA-256-pinned OSM responses named by each export, deduplicates elements by type and ID, intersects eligible outdoor nodes and ways with the box, and counts their primary tags. For each tag it reports which parser role the element received, if any. An element can carry multiple tags. A point on a crossing way can influence the scene indirectly. A building outline can become the outer ring of a relation. Neither case can be counted as a missing object solely from a missing stand-alone role. Relations, underground features and untagged or unmapped objects are outside this particular inventory. Actual mesh coverage requires a separate readback at source locations. [Both pilot inventories](inventory.json)

| Part of the physical world | Current ordinary generation | Remaining work and how to verify it |
| --- | --- | --- |
| Relief, ground and geology | Metric terrain tiles, global elevation and land-cover materials | Recover cliffs, banks, cuttings, embankments, terraces, rock faces, beaches and dunes. Grade slopes, heights and silhouettes against independent terrain profiles. |
| Water and drainage | Mapped water bodies, pools and stream or canal corridors | Reconstruct shorelines, banks, islands, waterfalls, channels, culverts, drains, wetlands, dams and weirs. Check water levels, dry paths and crossings, including dry-season uncertainty. |
| Vegetation and agriculture | Trees, groves, grass, meadows and broad land cover | Place hedges, tree rows, shrubs, orchards, crops, planters and individual crown extents. Test crown overlap, heights and whether vegetation obscures paths. |
| Buildings and landmarks | Footprints, parts, courtyards, estimated or tagged height, supported roof forms, domes, some doors and covered routes | Recover roof ridges and equipment, towers, porches, columns, stairs, balconies, windows, doors, facade relief, materials and shopfronts. Test silhouettes, roof and facade errors, opening placement and uncertainty at walking height. |
| Roads and accessibility | Roads, cycleways, sidewalks mapped as ways, junctions, crossings, paths, stairs and some handrails | Model actual edges and widths, curbs and curb ramps, medians, refuge islands, lane markings, ramps, tactile paving and driveway transitions. Check continuity and edge/height errors, separating pedestrian and vehicle networks. |
| Grade separation and major transport | Bridge decks and simple mapped surface routes | Reconstruct piers, abutments, retaining walls, overpasses, tunnel portals, multilevel station approaches, rail tracks/platforms, tram infrastructure, airports and cableways. Test vertical order, approach continuity and clearances. |
| Streets, boundaries and public space | Benches, lamps, wall segments and point bollards | Add fences, gates and openings, guardrails, cycle racks, hydrants, bins, shelters, signs, signals, parking bays, outdoor seating, fountains, playgrounds and sports equipment. Verify count, orientation, scale, position and clear pedestrian width. |
| Commercial and civic identity | Building and POI names exist where mapped; many POIs have no visible representation | Associate shops, cafés, public facilities, station entrances, street names, wayfinding, monuments and public art with the correct entrance, wall or site. A business point alone cannot determine the storefront shape or sign design. |
| Industry, infrastructure and waterfronts | Generic footprints and land cover | Add power poles, lines, substations, towers, tanks, silos, solar arrays, cranes, quays, piers, docks, breakwaters and lighthouses. Check spans, foundations, shoreline placement and height. |
| Regional landscapes and appearance | Global coarse land cover with generic materials | Handle forests, farmland, deserts, mountains, coasts, islands, snow/ice and dense or informal urban areas. Measure class coverage and fidelity on held-out regions. Explicitly record source date, seasonal uncertainty, and measured versus estimated materials. |
| Runtime world behavior | Outside the static generation milestone | Traffic, pedestrians, wildlife, wind, waves, weather, seasons, day/night lighting, sound, interiors and interactive doors are separate runtime layers. A static export can preserve road connectivity, lamp positions and water boundaries for those layers. |

## Implementation order

1. Grade and fix shared surfaces first. In the Berkeley snapshot, 227 curb nodes and 44 retaining-wall ways have no stand-alone parser role. A curb point can anchor a crossing transition; its position alone cannot locate an entire curb. Check both sides of each crossing and compare path-to-road and high-to-low terrain profiles before calling the geometry accurate.
2. Add repeated objects with explicit locations. Berkeley contains 81 bicycle-parking nodes, 39 fence ways, 30 hydrant nodes and 34 linear bench ways without their own parser role. A bicycle-parking node can describe an entire facility. Use tagged capacity and rack type where available; count facilities separately from individual stands. The Nairobi box also contains four tree-row ways.
3. Preserve site identity and deploy building improvements in parallel with outdoor feature support. Rank blocks by missing facade and roof evidence, recover metric geometry where possible and keep inferred shapes identifiable. An artwork or memorial point can establish a location while leaving the artwork's form unknown.
4. Re-run inventory, actual GLB probes and identical pedestrian views for each new feature. Record eligible, generated, geometrically verified and independently measured counts separately. Include at least one positive transfer case before claiming geographic generalization. Repeat on mountain, coastal, agricultural, industrial and dense urban boxes beyond the two initial pilots.

## First additional feature

The point-bollard renderer uses node coordinates, optional metric width and height tags, and material where supported. Fallbacks are a circular 18 cm wide, 1 m tall post. Removable and rising bollards are shown deployed. A node establishes a point barrier; bollard lines and row counts require different geometry. [Exported mesh probes](bollard-probes.json)

## Benches mapped as lines

The P24 inventory counted 34 Berkeley bench ways without a stand-alone role. P27 adds 20 as seating meshes in the ordinary export. The eligible ways are open lines with an explicit supported seat material and no barrier classification. The 201.69 m total is the mapped line length. Seat width and height default to 0.46 m each; the masonry seat profile, wooden seat thickness and supports are inferred. Closed rings, retaining-wall combinations and unspecified materials remain unresolved. Point benches continue to use the existing point renderer.

The [grade](linear_benches.py) samples every half metre starting 0.25 m along each eligible way. It intersects the candidate seat material and subtracts the top of the pre-existing terrain or relevant scenery at that coordinate. The first build followed bare survey elevation along raised paving. The revised build references the generated supporting surface. Five of 405 probes still fall outside the chosen 0.30–0.65 m band. This verifies generated height relative to its surroundings; it does not measure actual seat height or construction. The fixed camera shows the longest mapped bench. [Results](linear-benches-grade.json)

## What the generator should know before using photos

For each bounding box, index sources by feature, acquisition date, licence, resolution and geographic coverage. The regional input is a polygon and the available measurements. Select geometry by what was measured. For example, a footprint with a level count supports a wall outline and approximate storey spacing. A surveyed opening polygon on that wall additionally supports a window at a known position. Keep separate counts for mapped instances, generated instances, independently verified instances and instances represented by an estimate. Record unavailable layers as unknown, since an empty tree inventory cannot establish that a tile has no trees.

| Additional exterior detail | Candidate construction input | Check on the exported scene |
| --- | --- | --- |
| Roof ridges, parapets, chimneys, rooftop equipment and solar panels | Explicit building-part polygons, semantic surface models or sufficiently dense height returns | Check roof breaks and equipment footprints, preserve the original envelope and grade data independently of fitting |
| Windows, arcades, recesses, awnings and shopfronts | Georeferenced opening polygons, measured elevations or facade-facing survey points | Check placement on the correct floor and wall, dimensions, visibility and openings per facade with usable observations |
| Path connections, bridge underpasses and accessible entrances | Connected ways, grade separation, mapped entrance positions, surveyed grades and widths | Walk a connected route across tile edges; measure usable width and clearance under each crossing |
| Utility and service areas | Mapped loading bays, service roads, waste enclosures, cabinets, overhead wires and substations | Check access, mapped endpoints and vertical clearances |
| Landscape detail and small structures | Surface polygons, canopy measurements, hedgerows, walls, individual monuments and mapped sports facilities | Check boundary position, height, orientation, scale, and openings through boundaries |
| Water at multiple levels and terrain transitions | Water surface or bank elevations, bridge crossings, cliff or retaining lines, breaklines | Probe both banks, deck and water height separately; check dry routes and geometric continuity at tile edges |

These are coverage targets. Each row requires evidence from a generated asset before claiming support. For instance, P28's held-out test found that a retrieved window layout identified 55 of 2,659 annotated windows from facade proportions alone. Keep inferred detail separately switchable so that it can be evaluated independently of surveyed geometry.

### Above-ground fire hydrants

The ordinary compiler now generates a stepped metal body for explicitly mapped pillar hydrants. The Berkeley inventory contained 30 hydrant nodes, of which 24 qualified. The assembled campus GLB contained metal at all 24 source coordinates. None supplied a measured height. The 0.80 m default, profile and material are estimates. Pipe, underground and unspecified types require separate geometry decisions. The audit JSON above describes the earlier snapshot of parser behavior. [Pillar mesh readback](pillar-hydrants-grade.json)

### Ground-level railings and barred fences

The shared compiler follows fence ways tagged as railing or bars. It keeps mapped gates open, traces bends and splits members at tile edges. For wood or metal railings it generates a top rail, a lower rail and posts; barred fences use closer vertical members. Material defaults to metal when unspecified, and member profiles and spacing are inferred. Separate upper-level railings require evidence of their supporting surface. [Berkeley readback](fence-probes.json) · [Cambridge transfer](cambridge-fence-probes.json)

### Bicycle parking

The ordinary generator builds two-sided stands where a mapped stand row or narrow rectangular area and a numeric capacity support a single-row layout. The physical spacing, 0.80 m crown height, 0.80 m span and tube section are estimates. A point-only parking location gives no row direction. A broader area can contain multiple rows. Both remain unresolved here. [Two-region trial](../../TRIALS.md)

### Four-region coverage check

A fresh run of audit.py's audit function used the pinned map responses from berkeley-bike-stands, cambridge-bike-stands, oakland-irregular-roof-creases and global-feature-inventory/nairobi. It found 282, 143, 109 and 28 distinct outdoor node/way tag combinations respectively. These are tag categories in selected boxes. A dense inventory measures mapping activity as well as physical features. [Current parser roles for each region](current-region-inventories.json)

The Berkeley input has 227 curb nodes, 24 waste baskets, eight utility poles and five flagpoles with no stand-alone parser role. The Oakland selection has 148 curb nodes. Nairobi has four mapped tree rows. Prioritize curb and path connections across regions, then pursue separate positive transfer tests for streetscape objects and planted landscapes. Counts of curb nodes alone cannot establish ramp widths, slopes or walkable connections.

For each future bounding box, track four counts by feature family: features observed in the inputs, eligible for a geometry rule, found in the exported mesh, and matched to independent measurements. Carry dimensions, materials and locations with separate provenance. A surveyed footprint, a tagged material and an estimated height can describe one object. For paths and buildings also grade their shared boundary: a good door and a good path can still produce an inaccessible entrance.

### Physical detail available before photos

Run the following from the repository root with the project environment. Each argument is an existing export with its matching OSM snapshot in the cache. The output preserves each tag value and element type. An empty value table means the selected outdoor nodes and ways supply no such attribute. Relations, subsurface structures, and unmapped objects require separate evidence. Bounds and checksums are recorded per selection.

```sh
PYTHONPATH=. python research/transfer/world-feature-inventory/physical_attributes.py build/berkeley-bike-stands build/cambridge-bike-stands build/oakland-irregular-roof-creases build/global-feature-inventory/nairobi
```

Of 60 checked attributes, the selected Berkeley, Cambridge, Oakland and Nairobi boxes contained 44, 32, 26 and 11 respectively. In Berkeley, 175 nodes explicitly mark a lowered curb, 39 a flush curb and five a raised curb. None specify kerb:height. The dataset identifies tactile paving at 204 nodes, explicitly marks it absent at 48, and marks three as incorrect. A way can cross multiple nodes and carry different information. The counts measure records and should never be summed to infer a physical patch count. Berkeley also has 89 ways tagged with step counts and 127 ways tagged with a handrail. Only eight outdoor ways give a roof shape, one gives a roof material, and one gives a building material. These counts refer strictly to the polygon intersection in this inventory. [Full attribute distributions](physical-attributes.json) · [OSM tactile paving semantics](https://wiki.openstreetmap.org/wiki/Key:tactile_paving)

For each family, preserve constraints between objects. A street signal needs a support; a recessed door needs a threshold and a walkable approach; a platform beside a track needs the correct relative elevation; a pier needs an actual connection to the shoreline. Grade coincident coordinates, support height, orientation and continuity on the assembled meshes. Small errors in those relationships can dominate an otherwise convincing individual mesh.

| Additional world settings to exercise | Geometry and relationships to check |
| --- | --- |
| Historic, religious and civic sites | Towers, arcades, colonnades, courtyards, statues, memorials, cemeteries, gates and plazas. Grade each observed landmark's silhouette, alignment and approach. |
| Transit and mobility | Bus stops, shelters, station entrances, cycle lanes, tram or rail track pairs, boarding platforms, crossings, grade-separated ramps, parking aisles, loading areas and ferry terminals. Check path and deck connectivity. |
| Rural and remote landscapes | Terraces, field boundaries, hedgerows, irrigation, farm buildings, isolated paths, forest edges, tree lines, cliffs, snowfields and seasonal rivers. Keep seasonal evidence dated. |
| Waterfront and exposed infrastructure | Seawalls, stepped banks, bridges, abutments, culverts, dams, docks, breakwaters, cranes, utility corridors, poles, cable spans and solar installations. Check relative heights at the waterline and roadway. |
| Recreation and public space | Courts and field markings, goals, bleachers, play structures, picnic areas, fountains, bicycle storage, shelters, bins, kiosks and outdoor seating. A POI may locate a facility while leaving its equipment layout unknown. |
| Commercial frontage and streetscape | Canopies, awnings, balconies, signs, shop entrances, traffic control, street names, lamps and street furniture. Place signed or measured items on the correct side and level; record inferred shape and dimensions. |

### Where learning earns its cost

Use the metric compiler for directly constrained objects. For sparse regions, compare each learned fallback against the ordinary generator on entire unseen regions. Score coverage, error in metres, and the fraction of individual buildings made worse. The existing height-prior trial improved median error on its measured Berkeley subset, with no eligible match accepted in the Nairobi pilot. A similar experiment for roofs or facade bays needs labeled geometry and a city-level holdout before model training is justified. Store the origin of each predicted dimension so a later agent can request evidence for the largest unresolved error. [Local height-prior trial](../global-atlas-heights/README.md) · [GlobalBuildingAtlas paper](https://essd.copernicus.org/articles/17/6647/2025/) · [City3D geometric reconstruction](https://arxiv.org/abs/2201.10276)

### Rebuild the combined campus experiment

Use the research environment and cached primary survey, map, roof and route evidence referenced by the P87 and P88 trials. Run from the repository root using fresh output directories. These commands exercise the Berkeley research adapter. The ordinary location-only compiler is still `python -m worldblox.build --bounds WEST SOUTH EAST NORTH --output DIRECTORY`.

```sh
PYTHONPATH=.:research/transfer/terrain-resolution:research/transfer/mapped-skylights:research/transfer/return-roofs python research/transfer/entrance-routes/stair_trial.py \
  --gated --shared --full --clip-grass --distribute --dem --post-spacing 3.584 --dsm \
  --path-entries --skylights --mask-host --return-planes --campus-roofs --preserve-measured \
  --risk-plane-gaps --short-flight --fit-landings --trim-approaches --batch-flights \
  --guard-joins --balance-ends --guard-seams --grounded-treads --cut-support --junction-support \
  --output build/berkeley-static-world-base
PYTHONPATH=. python research/berkeley/wall-observability/setback_trial.py build/berkeley-static-world-base build/berkeley-static-world
PYTHONPATH=. python -m worldblox.verify build/berkeley-static-world
```

Keep the base directory alongside the derived build. The assembled campus.glb is self-contained; some individual tile and terrain files in the derived directory reference the base. The integrated export includes 14 measured wall setbacks, 21 supported baskets, 66 tiles, 400 building features and 2,014,250 triangles. The mesh check reported zero topology defects. Reopening the combined scene reproduced the wall and basket measurements from the separate trials. The tactile paving candidates are tile experiments. [Integrated wall probes](../../berkeley/wall-observability/integrated-export-grade.json) · [Integrated basket probes](campus-integrated-baskets.json) · [Tactile paving experiments](../tactile-paving/README.md)

## Walking-distance coverage across regions

The four audited boxes contain 47 mapped gate nodes at Berkeley, 51 in Cambridge, seven in Oakland and four in Nairobi. The parser uses gate nodes to leave openings in eligible walls and fences. The audit found no stand-alone gate role for these nodes. A gate leaf, posts and an unobstructed route are three different checks. A route intersection labelled as a traffic signal also gives insufficient evidence to place a pole precisely at the node. Berkeley and Oakland respectively contain 21 and 28 signal nodes without a stand-alone role. Other measurable opportunities include 28 hedge ways at Berkeley, six in Cambridge and four tree-row ways in Nairobi. Counts describe these selected boxes only. [Source-tag counts](entrance-boundaries.json)

For a new bounding box, record five things for each feature family in the table above: mapped or surveyed features, features the parser recognized, geometry recovered from the export, independent observations available for grading, and failures. Keep features with unknown source coverage separate from confirmed absences. For gates, paths and building entrances, also probe the joins between independently generated meshes. A correct object count can coexist with an impassable route. For regional transfer, freeze the rule before applying it to a second box, and report the number of eligible examples even when it is zero.

### P132–133. Upper facades and planted boundaries

P132 tested whether repeated facade depths transfer across survey flights on four Evans Hall frontages. The input was the P125 path-aligned strip extraction, limited to 111–140 m absolute elevation. For each two-metre station the control predicts its median wall depth. The candidate adds a shared twelve-bin height profile with the period selected on construction returns. We held out each primary flight strip in turn and independently scored the older survey. Three walls had older overlap. The strongest improvement reduced absolute depth error from 0.258 to 0.210 m over 795 returns at a period of 4.05 m. The other two improved by 0.029 and 0.010 m. A pooled depth profile does not locate an individual opening or distinguish ledges from other protrusions. Keep this as a candidate for localized measurements. [Per-wall readings](upper-wall-readings.json) · [Fitting program](upper_walls.py)

P133 added ground-level linear hedges to ordinary map generation. The shared rule sweeps the mapped line, splits at mapped gates, clips to tiles and builds a foliage solid on exported terrain triangles. All 28 Berkeley and six Cambridge features lacked height and width tags. The 0.8 m width and 1.2 m height are explicit priors. The frozen Berkeley package acquired 3,316 triangles across 13 of 66 tiles. Cambridge acquired 284 triangles in six tiles. One interior probe per way found the expected terrain-relative top within 2 cm on all 34 ways. A synthetic gate on sloping terrain exercises clearance and tagged dimensions. Neither check measures a living hedge independently. The fixed Berkeley view shows a continuous planted boundary but its flat top and uniform color are visible at walking distance. Area hedges and individual branch or leaf geometry remain open. [Mesh readback](hedge-readback.json) · [Package generator](package_hedges.py)

### P215–216 • Tagged bench fittings on campus paths

Of 160 mapped point benches in the Berkeley grid, 75 have explicit backrests and 25 also have armrests. The original ordinary mesh left 5 cm of air between the back board and seat, and ignored the armrest tag. The ordinary point-prop compiler now seats the backrest on two supports and models two arms with uprights when mapped. Metal, number and position of supports, dimensions and profile are construction priors.

The frozen-campus trial matched 72 existing seat tops by their triangle areas, paired centroids and common elevation. The package adds 72 pairs of back supports and all 25 pairs of arms. Three map records were skipped: one seat at a tile edge and two entries at identical coordinates. All 194 added left/right probe positions were inside the reloaded hardware in the assembly. The full verifier reloaded 1,083 meshes in 66 tiles and reported no topology defects. Two fixed before/after camera pairs were rendered in Blender; the camera sites are adjacent. Neither hardware measurements nor Roblox collisions were independently verified.

```sh
PYTHONPATH=. python research/transfer/world-feature-inventory/bench_hardware.py build/berkeley-campus-evans-paired build/berkeley-campus-bench-fittings
PYTHONPATH=. python -m pytest -q tests/test_mapdata.py
```

The same packaging rule on build/cambridge-bike-stands matched its one tagged backed bench. Both exported support probes passed. The tests directory passed all 143 tests. Unrestricted pytest discovery also includes an experimental Giannini registration test and stopped at collection because the project environment lacks pycolmap.

### P217–219 • Ground contacts in the exported campus

The ordinary spatial index buffers point features by 8 m before querying a tile. An exact-area matcher on individual triangles had missed a split seat in the previous audit. Unioning coplanar seat fragments across material meshes recovers all 160 point-bench map records at 159 unique seats, including the tile-edge seat and two coincident records. This verifies the seat surface; the earlier hardware package still omits fittings for those two physical seats.

The complete-campus scan sampled both leg bases at their corners and centres. Twenty legs cleared the selected paving and ground layers by more than 5 cm over their whole base. Downward rays then checked every scene mesh for closer supporting surfaces. Fourteen legs on 12 benches qualified for a local extension (approximately planar centre, all corners within 25 cm). The other six require separate inspection of their foundations and placement. The largest initial gap was 1.53 m.

P218 projected four corners of each extension onto underlying surfaces. P219 sampled a 5 × 5 grid and triangulated the underside. At 896 off-grid comparison rays, existing sole gaps ranged from 5.3 to 23.6 cm. Four-corner and sampled fits put 863 and 894 rays within 2 cm of the ground respectively. The sampled fit left at most 2.5 mm of air and penetrated the support by as much as 2.65 cm near a surface break. These measure contact with the exported scene. The physical bench installations lack independent measurements. Two fixed walking cameras were rendered from the full export. This pass is a research postprocessor on existing campus geometry.

```sh
PYTHONPATH=. python research/transfer/world-feature-inventory/bench_contacts.py build/berkeley-campus-bench-fittings build/bench-seat-contacts.json
PYTHONPATH=. python research/transfer/world-feature-inventory/bench_feet.py build/berkeley-campus-bench-fittings build/bench-seat-contacts.json build/berkeley-campus-bench-soles --sample-sole
PYTHONPATH=. python research/transfer/world-feature-inventory/bench_sole_grade.py build/berkeley-campus-bench-fittings build/berkeley-campus-bench-soles build/bench-seat-contacts.json
```
