"""Cross-check city compiler receipts and write the measured release description."""
import json
from collections import Counter
from pathlib import Path

root = Path('build/san-francisco-detailed')
load = lambda p: json.loads(p.read_bytes())
index = load(root/'index.json')
verified = load(root/'coverage.json')
seams = load(root/'northeast-terrain-seams.json')
geodata = load(root/'offline-native-source-checks.json')
ground = load(root/'independent-ground-usgs.json')
stats = ground['navd88_summary_m']
inputs = load(root/'source-snapshots.json')['districts']
records = index['districts']
assert len(records) == index['selection_count'] == verified['verified_districts'] == 390
assert verified['complete'] and not index['failure_count'] and seams['decoded_districts'] == 9
assert set(inputs) == {r['id'] for r in records}
total = Counter()
families = Counter()
composition = Counter()
empty = []
profile_hash = load(root/'selection.json')['city_profile_sha256']
for record in records:
    did = record['id']
    d = load(root/'districts'/did/'Generation evidence.json')
    place = root/'Roblox Studio'/(did+'.rbxlx')
    assert place.is_file() and place.stat().st_size == record['place_bytes']
    assert record['meters_per_stud'] == .28 and d['geometry_path'] == 'compiler to native MeshParts'
    assert not d['tile_checks']['meshes_with_topology_defects'] and d['city_profile']['sha256'] == profile_hash
    total.update({k:record[k] for k in ('tiles','facade_modules','openings','archived_bytes','place_bytes','unsupported_facade_modules','shape_triangles')})
    total.update({'storefront_bays': d['storefront_bays'],'inferred_and_mapped_doorways':d['recessed_facades']['doorways'],'mapped_doorways':d['mapped_doorways'],'tile_terrain_edges_checked':d['tile_checks']['shared_terrain_edges_checked']})
    total.update({'paving_'+k:v for k,v in d['paving'].items() if isinstance(v,int)})
    families.update(d['facade_families'])
    composition.update(row['composition_source'] for row in d['city_buildings'])
    if not d['tile_checks']['unique_building_features']:
        empty.append(did)
assert total['facade_modules'] == verified['facade_placements_verified']
assert len(list((root/'Roblox Studio').glob('*.rbxlx'))) == len(records)
osm = verified['raw_osm_inventory_comparison']
direct = osm['direct_native_osm_ids']
parents = osm['additional_osm_parent_ids_represented_by_parts']
matched = direct+parents
raw = osm['raw_county_building_and_part_ids']
unmatched = osm['county_osm_ids_without_matched_representation']
report = {'method':'Rohit Raman native city-profile streetscape compiler','original_commit':'f561562','city_profile':'sf-facades-1','scale_m_per_stud':.28,'native_places':len(records),'district_span_m':640,'statistics':dict(total),'native_archive_verification':verified['complete'],'regional_osm_inventory':osm,'family_counts_by_district_occurrence':dict(families),'family_assignment_sources_by_district_occurrence':dict(composition),'districts_without_compiled_building_features':empty,'independent_ground_checks_navd88':stats,'detailed_place_file_selection':'San Francisco districts.html','verification_scope':'Original native files and geographic evidence checked offline. District files are independent; no gameplay or live Studio verification for this release.'}
(root/'generation-summary.json').write_text(json.dumps(report,indent=2)+'\n')
boundaries = f"{seams['neighbor_pairs']:,} adjoining district pairs and {seams['posts_compared']:,} sampled ground-edge positions"
content = f"""# San Francisco in Worldblox

The [Financial District to the Ferry Building](Northeast%20San%20Francisco/Financial%20District%20and%20Embarcadero.rbxlx) is the continuous northeast showcase. It spans the Transamerica Pyramid, Salesforce Tower and the Ferry Building. The 1.24 km by 0.97 km output includes 63 tiles, 1,038 building features, 87,016 facade placements and 89,339 recessed openings. [Native showcase verification](Northeast%20San%20Francisco/fidi-showcase-verification.json) · [Neighborhood-level results](northeast-coverage.md) · [Skyline preview](fidi-native-preview.jpg).

Open the [geographic district index](San%20Francisco%20districts.html) to choose a place. [North Beach](North%20Beach.rbxlx) opens the district containing Washington Square. The [Roblox Studio folder](Roblox%20Studio/) contains all {len(records)} generated places. Opening a place and pressing Play assembles its embedded native meshes in Studio. This release was checked offline.

[Generated North Beach waterfront preview](north-beach-native-preview.jpg) · [OpenStreetMap and imagery source receipts](offline-native-source-checks.json) · [Machine-readable results](generation-summary.json)

## What ran

Each 640 m district uses Rohit Raman’s `rebuild_campus.py --city-profile … --bounds … --streetscape` command from native baseline `f561562`, on merged base `6daeeb0`. The San Francisco profile selects and fits the repo’s facade geometry. `--generation-only` lets the same packager save an unbuilt district without a street-level camera. The ordinary roof, pavement, physical window recess and native MeshPart paths run in each district. District-to-city transforms preserve the geographic frame at 0.28 m per stud.

| Measured from saved places and their compiler receipts | Result |
| --- | ---: |
| Native district places | {len(records):,} |
| Compiler tiles | {total['tiles']:,} |
| Verified facade placements | {total['facade_modules']:,} |
| Physical recessed openings | {total['openings']:,} |
| Unsupported facade placements | {total['unsupported_facade_modules']:,} |
| Unique county OSM building and part IDs represented directly or through their parts | {matched:,} of {raw:,} |
| Size of the original native places | {total['place_bytes']/1e9:.2f} GB |
| Size of their lossless Zstandard archives | {total['archived_bytes']/1e9:.2f} GB |

Some OSM IDs describe parts or parent outlines. {direct:,} source IDs had direct output matches and another {parents:,} parents were represented by modeled parts. {unmatched:,} raw source IDs had no matched representation. [Archive and geographic readback](coverage.json)

## What the measurements establish

* All 20 Census county land components fit within the verified district rectangles. The land covers 120.824 km². Rectangular edge cells add water and neighboring context. The [district boundaries](districts.geojson) include the mainland and the bay and Farallon islands.
* The northeast check covered nine 640 m districts spanning the Financial District, Chinatown, North Beach and the Embarcadero. It decoded {boundaries}. Mean vertical difference was {seams['mean_absolute_difference_m']:.4f} m, maximum {seams['max_vertical_difference_m']:.3f} m. {seams['pairs_above_10cm']} pairs exceeded 10 cm. [Ground seam readback](northeast-terrain-seams.json)
* The native ground surface had mean absolute error of {stats['mean_absolute_m']:.2f} m, median absolute error of {stats['median_absolute_m']:.2f} m, and maximum error of {stats['max_absolute_m']:.2f} m at 21 independent USGS controls across seven mainland neighborhoods after datum conversion. These checks sampled terrain under mapped buildings, roads and footways. The vertical conversion has a published accuracy of 2.128 m. [Point measurements, source files and transformation](independent-ground-usgs.json)
* The stock native Golden Gate roadway lies near the water at the tested midspan locations. Native elevation was approximately 0.38 m EGM2008 at both points. USGS classified bridge-deck returns had median elevations of 81.62 m and 81.66 m NAVD88. Six small offshore land components have no height variation in the source terrain. [Golden Gate native readback](golden-gate-native-check.json) · [Independent bridge returns](golden-gate-class17-holdout.json) · [Offshore source samples](land-source-support.json)
* Facades use the photo-informed SF family profile and stable procedural fitting. Individual window locations are inferred. In the matched North Beach ablation the family assignment changed for six of 1,146 features. The SF run produced 25,385 recessed openings versus 25,368 for the shared profile, using identical map data, survey and cameras. [Matched native baseline and SF candidate](north-beach-profile-comparison.json)

## Native code checks

The clean replay checkout passed 194 generator tests and skipped two. A North Beach district and the Financial District showcase also received full native payload checks. [Test transcript](compiler-tests.txt) · [District repair readback](native-brick-repair.json) · [Follow-up district comparisons](pavement-replay-verification.json).

## Reproduce a district

Start from the private Worldblox repository at the base revision above. Apply the [SF replay overlay](native-sf-replay-overlay.zip) in a clean checkout and follow the San Francisco README inside it. The original launch command, frozen inputs, individual archive hashes, and local-to-city transforms are recorded below. All 390 are independent places. A single place containing the fully assembled city would be a separate packaging step.

[Original launch recipe](recipe.json) · [Replay source hashes](native-sf-replay.json) · [Clean-checkout byte comparison](pinned-replay-x16_z8.json) · [Frozen district sources](source-snapshots.json) · [County archive index](index.json)

Map data © OpenStreetMap contributors via Geofabrik. Land faces come from the U.S. Census Bureau. Elevation comes from Copernicus DEM and land cover from ESA WorldCover. The aerial locator uses imagery served by the USGS National Map. The city profile credits its photographic references individually.
"""
(root/'San Francisco generation.md').write_text(content)
print(len(records),'native places;',total['facade_modules'],'verified facade placements;',total['openings'],'openings')
