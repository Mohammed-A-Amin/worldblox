"""Join the area assignment, frozen audit and local readbacks into review.json."""
import json
from pathlib import Path

from inspect_native import META
from probe import read
from wall_candidate import digest

HERE = Path(__file__).parent
DETAIL = HERE.parent.parent
ASSIGNMENT = next(r for r in read(HERE.parent / "assignments.json") if r["id"] == "15")
AUDIT = DETAIL / "baseline-audit.json"
CATALOGUE = DETAIL / "campus-photo-catalogue-expanded.json"
PHOTOS = DETAIL / "photo-reference/download-receipt.json"
COMPLETE = DETAIL / "complete/Rebuilt/geometry/manifest.json"
LEDGER = Path("research/TRIALS.md")

GROUPS = [
    ("Morrison Hall", ["w24024670"], "Music Buildings complex"),
    ("Hertz Hall", ["w24024671"], "Music Buildings complex"),
    ("Hertz–Morrison shared archway / covered walkway", ["w312354278"], "Music Buildings complex"),
    ("Hargrove Music Library", ["w24025047"], None),
    ("Bauer Wurster Hall", ["r6415953.1", "r6415953.4", "w431329069", "w431329071", "w669491478", "w669491481", "w669491483"], None),
    ("Minor Hall", ["w24024672"], None),
    ("Minor Hall Addition", ["r14526854.0", "w1090888145", "w1090888146", "w1090888147", "w1090888165"], None),
    ("Unnamed lockable shed", ["w1549191798"], None),
    ("Unconfirmed Piedmont footprint north of 2224", ["w118112312"], None),
    ("2224 Piedmont Avenue", ["w118112314"], None),
    ("Berkeley Haas Entrepreneurship Hub / 2232 Piedmont Avenue", ["w118112324"], None),
    ("Unconfirmed Piedmont footprint between 2232 and 2240", ["w118112329"], None),
    ("2240 Piedmont Avenue", ["w118112313"], None),
    ("Calvin Laboratory", ["w24025046"], None),
    ("Student Services Building", ["w32224838"], "Haas School of Business"),
]

SOURCES = {
    "shared_archway": "https://music.berkeley.edu/topics/facilities",
    "accessible_hertz_entry": "https://odac.berkeley.edu/navigating-berkeley/buildings/public-venues",
    "2224_piedmont": "https://www.berkeley.edu/map/2224-piedmont-ave/",
    "2232_piedmont": "https://capitalstrategies.berkeley.edu/node/810",
    "2240_piedmont": "https://www.berkeley.edu/map/2240-piedmont-ave/",
    "student_services": "https://www.berkeley.edu/map/haas-school-of-business/",
    "hargrove": "https://www.lib.berkeley.edu/libraries/music-library",
    "historic_hertz_south_terrace": "https://digicoll.lib.berkeley.edu/record/265187/files/berkeley_space_plan_v3_5-9.pdf#page=173",
}


def index(data, key):
    return {r[key]: r for r in data}


def main():
    ids = ASSIGNMENT["building_ids"]
    tiles = ASSIGNMENT["tiles"]
    audit = index(read(AUDIT)["building_records"], "id")
    catalogue = read(CATALOGUE)["buildings"]
    native = index(read(META)["features"], "id")
    complete = index(read(COMPLETE)["features"], "id")
    records = read(PHOTOS)["records"]
    names = {i: name for name, group, _ in GROUPS for i in group}
    assert set(names) == set(ids) and sum(len(g[1]) for g in GROUPS) == len(ids)
    observations = []
    for i in ids:
        assert audit[i]["tile"] == native[i]["owner"] == catalogue[i]["tile"] in tiles
        photos = []
        for photo in records:
            if i not in photo["features"] or photo["status"] != "downloaded":
                continue
            path = PHOTOS.parent / photo["file"]
            assert digest(path) == photo["image_sha256"]
            photos.append({"url": photo["url"], "sha256": photo["image_sha256"], "path": str(path)})
        observations.append(dict(
            id=i, building=names[i], tile=native[i]["owner"], mapped_parent=catalogue[i]["parent"],
            native_shell_nodes=audit[i]["native_shell_nodes"],
            native_procedural_modules=audit[i]["procedural_modules"],
            independent_facade_faces=audit[i]["independent_facade_faces"],
            historic_roof_comparison=audit[i].get("historic_roof_comparison"),
            p516_pieces=[dict(roof_method=p["roof_method"],
                             roof_range_m=[p["min_roof_elevation_m"], p["max_roof_elevation_m"]],
                             mapped_doors=p.get("mapped_doors", [])) for p in native[i]["pieces"]],
            integrated_manifest_present=i in complete,
            integrated_manifest_feature_matches_p516=complete.get(i) == native[i],
            photo_candidate_count=len(catalogue[i]["candidate_files"]), official_photo_receipts=photos,
        ))

    wall = read(HERE / "wall-receipt.json")
    samples = wall["sections"]
    assert len(samples) == 15 and all(s["native_hardscape_m"] is None for s in samples)
    assert all(abs(s["trial_mesh_top_hit_m"] - s["trial_top_m"]) < 1e-6 for s in samples)
    paths = read(HERE / "native-probes.json")
    site = {}
    for tile in tiles:
        p516_ground = META.parent / f"terrain/{tile}.npy"
        complete_ground = COMPLETE.parent / f"terrain/{tile}.npy"
        geometry = paths["native_triangle_counts_by_material_and_feature"][tile]
        site[tile] = dict(paths["mapped_context"][tile], native_render_foliage_triangles=geometry.get("foliage", 0),
                          native_render_ground_triangles=geometry.get("ground", 0),
                          terrain_npy_sha256=digest(p516_ground),
                          integrated_terrain_matches_p516=digest(p516_ground) == digest(complete_ground))
    covered_samples = [s for way in ("751212251", "751212252", "1318006529") for s in paths["paths"][way]]
    assert len(covered_samples) == 94
    assert all(s["levels_m"].get("pavers") for s in covered_samples)
    assert all(.027 <= max(s["levels_m"]["pavers"]) - max(s["levels_m"]["ground"]) <= .029
               for s in covered_samples)
    artifact = HERE / "hertz-east-retaining-wall.obj"
    obj = artifact.read_text().splitlines()
    assert sum(line.startswith("v ") for line in obj) == 60
    assert sum(line.startswith("f ") for line in obj) == 116
    review = dict(
        area_id="15", covered_ids=ids, tile_ids=tiles, source_links=SOURCES,
        source_sha256={str(p): digest(p) for p in (AUDIT, CATALOGUE, PHOTOS, META, COMPLETE, LEDGER)},
        building_groups=[dict(name=n, ids=g, complex=c) for n,g,c in GROUPS],
        identification_notes=[
            "Campus map pins for 2224, 2232 and 2240 Piedmont fall inside the assigned mapped footprints. The Entrepreneurship Hub is a renovation at 2232.",
            "The Berkeley Music department confirms the shared archway and plaza; the mapped roof polygon shares nodes with both door approaches.",
            "w118112312 and w118112329 are distinct, untagged building footprints; the 2222 and 2234 addresses are plausible leads, pending exact pin or parcel confirmation.",
            "Minor Hall Addition and Bauer Wurster groupings follow the catalogue's multipolygon and part parent IDs. The nearby lockable shed is separately mapped.",
        ],
        verified_observations=observations, surroundings=site,
        localized_path_check=dict(osm_way_ids=[751212251,751212252,1318006529],
                                  pavers_hits=94, sampled_points=94, resolution_max_spacing_m=.5,
                                  paving_top_above_native_ground_m=.028,
                                  w751212251_points_under_canopy="20/20",
                                  w1318006529_points_under_canopy="38/39"),
        visual_observations=[
            "Hertz's official photo shows a tall glazed grid beneath a pronounced pitched roof; 213 native procedural modules and zero independently registered façade faces. Native historic roof MAE is 2.56 m. Establish the photographed elevation and independent geometry before editing.",
            "Calvin's official photo shows the low sloped reddish roof with pronounced circular overhang over the vertically divided wall. P516 manifest reports a zero-range roof at 124.108 m and the frozen audit has no historic roof score. A source with roof pitch and eave dimensions is needed.",
            "Official Wurster photo shows open repetitive exposed bays on a lower wing and a distinct tower. Keep the photographed character as a registration target. The trial ledger already records clearing all 22 tested Wurster pavement overlaps in the P516 assembly.",
            "Minor Hall's official photo shows repetitive masonry openings and a pitched tile roof. Minor Hall Addition's shows a recessed multi-level concrete façade. The two are independently identifiable; the photos are unregistered.",
            "Hargrove, eHub, Student Services, shed and unnamed structures were checked against the mapped and frozen geometry records. Exact façade layouts are unresolved. The Haas official source places Student Services within the shared courtyard complex.",
        ],
        proposed_changes=[dict(id=wall["id"], tile=wall["tile"], source_links=wall["source_links"],
                               exact_scope=f"First two OSM nodes {wall['osm_node_ids']} only. Reintroduce the mapped concrete retaining-wall segment east of Hertz Hall as a terrain-fitted trial.",
                               baseline_hardscape_hits="0/15", candidate_mesh_top_hits="15/15",
                               length_m=wall["length_m"], nominal_thickness_m=wall["trial_thickness_m"],
                               ground_crossfall_m=[min(abs(s["terrain_sides_m"][1]-s["terrain_sides_m"][0]) for s in samples),
                                                   max(abs(s["terrain_sides_m"][1]-s["terrain_sides_m"][0]) for s in samples)],
                               nearest_mapped_route_centerline_m=min(wall["nearby_route_centerline_distance_m_sample_step_0_1_m"].values()),
                               transform=wall["transform"], source_sha256=wall["source_sha256"],
                               artifact=str(artifact), artifact_sha256=digest(artifact),
                               disposition="Candidate only. Map supports position and material. Height, thickness and exposed cap remain provisional. Confirm edge clearance and physical section before enabling collision or merging.")],
        unresolved_gaps=[
            "No tree-by-tree crown registration or species verification. Foliage triangle counts show output presence, while OSM tree nodes are sparse and incomplete.",
            "Stairs were inventoried from OSM for each tile. Tread counts, landings, clearances and inaccessible approaches still need route-level geometry checks.",
            "The official accessible Hertz door has an automatic opener. It has not been independently matched to the modeled west-side door and no actuator geometry is proposed.",
            "Integrated manifest and terrain were read during compilation. No integrated native package geometry or Studio walking test was used.",
            "Retaining wall is based on the frozen map and native ground crossfall; actual masonry profile and exact visible height need current ground imagery or survey.",
        ],
        artifact_paths=[str(HERE / name) for name in (
            "wall_candidate.py", "hertz-east-retaining-wall.obj", "wall-receipt.json",
            "inspect_native.py", "native-probes.json", "probe.py", "build_review.py", "PLAN.md")],
    )
    assert all(Path(p).is_file() for p in review["artifact_paths"])
    (HERE / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    print(f"Verified {len(ids)} feature IDs, {len(tiles)} tiles, {len(samples)} wall probes, {len(covered_samples)} paved samples.")


if __name__ == "__main__":
    main()
