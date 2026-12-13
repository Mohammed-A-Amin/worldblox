"""Assemble the area inventory and trace every observation to its local evidence."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from inspect_area import DETAIL, OUT, read

NATIVE = Path("build/berkeley-native-p516/Rebuilt/geometry")
CANDIDATE = DETAIL / "complete"
BASELINE = DETAIL / "baseline-audit.json"
CATALOGUE = DETAIL / "campus-photo-catalogue-expanded.json"
RECEIPT = DETAIL / "photo-reference/download-receipt.json"
HAAS_TOUR = "https://haasug.berkeley.edu/portal/selfguidedtour.pdf#page=1"
CHEM_HISTORY = "https://chemistry.berkeley.edu/berkeley-chemistry-1868-to-present"
PLAZA_PHOTO = "https://chemistry.berkeley.edu/sites/default/files/styles/panopoly_image_original/public/gilman-hall.jpg?itok=gD8of-BU&timestamp=1574106001"
CLOSE_PHOTO = "https://chemistry.berkeley.edu/sites/default/files/styles/panopoly_image_original/public/pet-biomolecule-eric-and-trent-fallon.jpg?itok=VARsfjCN&timestamp=1748914115"

GROUPS = {
    "Old Chemistry Building cupola (Chemistry Plaza monument)": ["w1248812994"],
    "Physics North and Physics South complex": ["w24024500.0", "w874446648"],
    "Hildebrand Hall": ["w24025035"],
    "Giauque Hall (laboratory below Chemistry Plaza)": ["w24025036"],
    "Gilman Hall": ["w24025037"],
    "Faculty Club": ["w24025448"],
    "Minor Hall Addition": ["w1090888144"],
    "Earl F. Cheit Hall": ["w1371942534", "w1379450170"],
    "Women’s Faculty Club": ["w24025450"],
    "Senior Hall": ["w25887540"],
    "Chou Hall": ["w431329214"],
    "Stadium Parking Garage": ["w1013176600"],
    "Gerson Bakar Faculty Building": ["w32224854"],
    "Shared Haas connection between Bakar Faculty and Student Services": ["w1037015080"],
}


def main():
    assignment = next(r for r in read(DETAIL/"area-reviews/assignments.json") if r["id"] == "11")
    ids, tiles = assignment["building_ids"], assignment["tiles"]
    assert sorted(ids) == sorted(fid for group in GROUPS.values() for fid in group)
    baseline = read(BASELINE)
    catalog = read(CATALOGUE)["buildings"]
    native = read(OUT/"p516-readback.json")
    assert baseline["sha256"] == native["place_sha256"]
    assert sorted(ids) == sorted(native["ids"])
    assert all(native["ids"][fid]["packed_nodes"] for fid in ids)
    manifest = read(CANDIDATE/"Rebuilt/geometry/manifest.json")
    manifest_areas = {r["id"]:r for r in manifest["features"] if r["id"] in ids}
    rows = {r["id"]:r for r in baseline["building_records"] if r["id"] in ids}
    local_receipts = {}
    for photo in read(RECEIPT)["records"]:
        for fid in set(photo["features"]) & set(ids):
            photo_path = RECEIPT.parent / photo["file"]
            assert sha256(photo_path.read_bytes()).hexdigest() == photo["image_sha256"]
            local_receipts.setdefault(fid, []).append(photo)
    inventory = {}
    for fid in ids:
        lead = catalog.get(fid, {})
        inventory[fid] = dict(native["ids"][fid], frozen_audit=rows[fid], mapped_parent=lead.get("parent"),
                              photo_candidates=lead.get("candidate_files", []),
                              official_visual_leads=lead.get("official_visual_leads") or [],
                              verified_local_photo_receipts=local_receipts.get(fid, []),
                              candidate_manifest_roof_methods=[p["roof_method"] for p in manifest_areas[fid]["pieces"]]
                              if fid in manifest_areas else None)
    routes = native["pedestrian_routes"]
    stairs = native["stairs"]
    probes = sum(r["probes"] for r in routes.values())
    stair_outliers = sorted(stairs.items(), key=lambda item: -item[1]["below_terrain_2cm"])[:5]
    area_bounds = [tile["bounds_east_south_m"] for tile in manifest["tiles"] if tile["id"] in tiles]
    nuclei = []
    for row in read(CANDIDATE/"survey-canopy.json")["accepted"]:
        x, z = row["east_south_m"]
        if any(x0 <= x < x1 and z0 <= z < z1 for x0, z0, x1, z1 in area_bounds):
            nuclei.append(row)
    cupola = read(OUT/"cupola-placement.json")
    artifact_names = ["inspect_area.py","p516-readback.json","probe_cupola.py","cupola-p516.npz",
                      "build_cupola.py","w1248812994-cupola.glb","cupola-placement.json",
                      "chemistry-plaza-reference.jpg","cupola-reference.jpg","write_review.py"]
    candidate_readback = OUT/"complete-readback.json"
    candidate_status = dict(assigned_features_present=sorted(manifest_areas),
                            assembled_origin_east_up_south_m=manifest["assembled_origin_east_up_south_m"])
    if candidate_readback.exists():
        artifact_names.append(candidate_readback.name)
        integrated = read(candidate_readback)
        assert set(integrated["ids"]) == set(ids)
        candidate_status.update(
            status="Completed native pack sampled offline",
            packed_place_sha256=integrated["place_sha256"],
            assigned_tile_chunks_decoded=integrated["chunks_decoded"],
            hildebrand=integrated["hildebrand"],
            paths_and_canopy={key:sum(route[key] for route in integrated["pedestrian_routes"].values())
                              for key in ("probes", "floor_hits", "paving_hits", "canopy_hits")},
            stairs={key:sum(stair[key] for stair in integrated["stairs"].values())
                    for key in ("stations", "paving_hits", "below_terrain_2cm")})
    else:
        candidate_status["status"] = "Read manifest and survey-canopy receipt. Completed native pack not available at report time."
    candidate_cupola = OUT/"cupola-complete.npz"
    if candidate_cupola.exists():
        artifact_names.append(candidate_cupola.name)
        data = np.load(candidate_cupola)
        candidate_status["cupola_and_giauque"] = dict(
            cupola_bounds_east_up_south_m=[data["vertices"].min(axis=0).tolist(),data["vertices"].max(axis=0).tolist()],
            packed_terrain_m=float(data["ground"]),
            giauque_roof_hit_m=float(data["host_top"]) if np.isfinite(data["host_top"]) else None)
    report = {
        "area_id":"11", "name":"Faculty Club and Haas", "covered_ids":ids, "tile_ids":tiles,
        "grouped_buildings":GROUPS, "building_inventory":inventory,
        "grouping_notes":[
            "w24024500.0 is the resolved shared Physics shell and w874446648 is the Physics South part, both under w24024500.",
            "w1379450170 is an overlapping Cheit west wing part. Its west boundary shares four raw map nodes with Cheit and has the level 1 door along Cheit Lane, consistent with the official Haas tour.",
            "w1037015080 is a separate unnamed layer 1 outline sharing boundary nodes with both the Bakar Faculty Building and the unassigned Student Services Building w32224838. The official Haas tour confirms walkways connect the original buildings. The exact floor and whether all of this outline is an exterior covered link remain unconfirmed.",
            "Minor Hall Addition is the mapped addition part under r14526854. The cupola is a standalone monument above Giauque, which remains a separate building."
        ],
        "verified_observations":{
            "native_scope":f"{native['chunks_decoded']} packed geometry chunks decoded from exactly three assigned tiles. Packed place SHA-256 matches the frozen audit.",
            "campus_paving_probe_scope":"Mapped pedestrian lines clipped to tile bounds, sampled at roughly 2 m. Coverage is a vertical surface hit and does not establish traversability. Canopy hits represent visible packed foliage overhead and do not measure clearance, density, or crown accuracy.",
            "paths_and_canopy":dict(routes=len(routes), stations=probes, walking_surface_hits=sum(r["floor_hits"] for r in routes.values()),
                                    paving_hits=sum(r["paving_hits"] for r in routes.values()), foliage_projection_hits=sum(r["canopy_hits"] for r in routes.values()),
                                    complete_candidate_survey_crown_nuclei_in_tiles=nuclei),
            "stairs":dict(mapped_stair_ways=len(stairs), stations=sum(r["stations"] for r in stairs.values()),
                          stations_with_paving_hit=sum(r["paving_hits"] for r in stairs.values()),
                          highest_paving_below_terrain_by_over_2cm=sum(r["below_terrain_2cm"] for r in stairs.values()),
                          scope="The native exporter batches stair treads by material along with adjacent paving. These samples flag terrain-versus-paving exposure. They do not prove the identity, geometry, or grade of individual treads.",
                          largest_problem_ways_by_sample_count=[dict(way=fid, **values) for fid, values in stair_outliers]),
            "mapped_door_geometry":{fid:r["packed_mapped_door_nodes"] for fid,r in inventory.items() if r["packed_mapped_door_nodes"]},
            "hildebrand_passage":dict(native["hildebrand"], interpretation="The declared OSM building passage w1034049275 passes this native probe. The two other ways are untagged footways and their physical floor remains unresolved. Do not use earlier assembled-mesh hits on the declared passage to justify cutting the native shell."),
            "haas_approaches":dict(source_url=HAAS_TOUR, observations=["Official tour shows a level change between Cheit Lane, Fisher Gate, O’Donnell Courtyard and upper Cronk Gate.", "The eastern approach includes stairs down to O’Donnell Courtyard and the west approach includes an accessible ramp. Packed vertical paving hits alone cannot identify those connected levels."]),
            "integrated_candidate":candidate_status
        },
        "proposed_changes":[{
            "id":"w1248812994", "tile":"r02_c06", "status":"Geometry trial ready. Integration gated on verified seat elevation and Giauque overlap.",
            "exact_scope":"Swap one native cupola building node for 41 local exterior pieces with an open support base, molded trim, eight pointed window panels, a curved hipped roof profile and finial. Candidate contains no changes to the Giauque shell or Chemistry Plaza paving.",
            "source_links":[CHEM_HISTORY, "https://www.berkeley.edu/map/latimer-hall/", PLAZA_PHOTO, CLOSE_PHOTO, "https://www.openstreetmap.org/way/1248812994"],
            "quantitative_check":cupola["photo_measurement"],
            "placement":cupola,
            "integration_gate":"Provisional transform seats on packed terrain at 101.795 m. The packed Giauque roof ray at center is 108.244 m, above the trial tip at 107.992 m, so this transform cannot be safely used in the packed scene as-is. Confirm which overlying plaza surface seats the photographed braces, check roof samples and constituent geometry in the final pack, and verify a visible candidate with a seated stand. The only frozen independent cupola roof hit lacks aligned vertical datum."
        }],
        "unresolved_gaps":[
            "Cupola absolute elevation, the support platform footprint and local Giauque roof contact remain unresolved. The relative morphology is fitted to one photograph and cross-checked qualitatively with a closer photo.",
            "Photo catalogue and download receipts support visual reference selection. The frozen audit records zero independently verified facade faces for the assigned IDs.",
            "Validate problematic stair surface merges against survey and distinguish actual treads from overlapping paving before applying any terrain cuts.",
            "Canopy heights, crown positions, overhang clearances, Haas level transitions and actual mapped-door sill heights need independent local checks.",
            "The Hildebrand results measure the host building collision shell at two heights and do not cover all props or full avatar traversal."
        ],
        "source_links":[HAAS_TOUR, CHEM_HISTORY, "https://odac.berkeley.edu/wayfinding/maps/loop-stops"],
        "local_inputs":{str(p):sha256(p.read_bytes()).hexdigest() for p in (
            BASELINE,CATALOGUE,RECEIPT,NATIVE/"manifest.json",Path("research/TRIALS.md"),
            Path("research/berkeley/accuracy-pilot/SURVEYED-CROSSINGS.md"))},
        "artifact_paths":[str(OUT/p) for p in artifact_names],
        "verification_commands":[
            'export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:research/berkeley/accuracy-pilot:/private/tmp/worldblox-native-deps-IwptJI',
            *[f"/private/tmp/worldblox-rohit-test-env-ublrKx/bin/python {OUT}/{script}" for script in (
              "inspect_area.py build/berkeley-native-p516 p516", "inspect_area.py build/berkeley-campus-detail/complete complete",
              "probe_cupola.py", "probe_cupola.py complete", "build_cupola.py", "write_review.py")],
        ],
    }
    assert all(Path(path).exists() for path in report["artifact_paths"])
    (OUT/"review.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print(f"Verified {len(ids)} IDs in {len(tiles)} tiles and wrote {OUT/'review.json'}")


if __name__ == "__main__":
    main()
