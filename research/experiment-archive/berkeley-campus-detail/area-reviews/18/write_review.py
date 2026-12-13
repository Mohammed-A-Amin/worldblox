"""Build the area review from pinned evidence and the local apron readback."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from shapely.geometry import LineString, Point
from worldblox.grid import Grid

from grade_aprons import OUT, NATIVE, read, sha


BASE = OUT.parent.parent
GEOMETRY = Path("Rebuilt/geometry")
MAP = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
CITY = "https://berkeleyca.gov/sites/default/files/documents/2024-11-14_ZAB_Item%203_Attachement4_2530%20Bancroft_AB1633%20Notice.pdf#page=106"
ANNEX = "https://arts.berkeley.edu/location-contact"
ACCESS = "https://odac.berkeley.edu/wayfinding/campus-buildings/student-center"
PLAZA = "https://www.berkeley.edu/map/lower-sproul-plaza/"
STAIRS = "https://www.berkeley.edu/map/sproul-plaza/"
TRIAL = Path("research/transfer/walkway-obstructions/chavez-joined-export.json")
ANNEX_IDS = {"w24025031", "w24025032", "w314522129", "w314522130"}


def photosheet(photos, names):
    sheet = Image.new("RGB", (960, 500), "#f5f5f5")
    draw = ImageDraw.Draw(sheet)
    for i, photo in enumerate(photos):
        path = BASE/"photo-reference"/photo["file"]
        assert sha(path) == photo["image_sha256"]
        image = ImageOps.contain(Image.open(path).convert("RGB"), (225, 188))
        x, y = i % 4 * 240, i // 4 * 250
        sheet.paste(image, (x + 7, y + 8))
        label = names[photo["features"][0]]
        draw.text((x + 7, y + 205), label[:34], fill="black")
        draw.text((x + 7, y + 221), photo["features"][0], fill="black")
    sheet.save(OUT/"official-photo-contact.jpg", quality=90)


def main():
    assignment = next(a for a in read(OUT.parent/"assignments.json") if a["id"] == "18")
    ids, tiles = assignment["building_ids"], assignment["tiles"]
    frozen_path = BASE/"baseline-audit.json"
    frozen = read(frozen_path)
    audits = {record["id"]: record for record in frozen["building_records"]}
    catalogue_path = BASE/"campus-photo-catalogue-expanded.json"
    catalogue = read(catalogue_path)["buildings"]
    receipt_path = BASE/"photo-reference/download-receipt.json"
    receipts = [item for item in read(receipt_path)["records"] if set(item["features"]) & set(ids)]
    photosheet(receipts, {i: catalogue[i]["name"] for i in ids})
    native = read(NATIVE/GEOMETRY/"manifest.json")
    integrated = read(BASE/"complete"/GEOMETRY/"manifest.json")
    assert native["assembled_origin_east_up_south_m"] == integrated["assembled_origin_east_up_south_m"]
    candidate_ids = {f["id"] for f in integrated["features"]}
    source = read(NATIVE/GEOMETRY/"sources.json")["map"]
    assert sha(MAP) in source["responses_sha256"].values()
    elements = read(MAP)["elements"]
    index = {element["type"][0] + str(element["id"]): element for element in elements}
    grid = Grid(native["bounds_wsen"])
    boxes = {tile.key: tile.polygon for tile in grid.tiles() if tile.key in tiles}

    groups = defaultdict(list)
    buildings = []
    for i in ids:
        cat = catalogue[i]
        tags = index[i.split(".")[0]].get("tags", {})
        parent = source["building_parent_ids"].get(i, i)
        address = " ".join(tags[k] for k in ("addr:housenumber", "addr:street") if k in tags)
        name = cat["name"] or address or "Unnamed mapped footprint " + i
        group = parent
        confidence = "Mapped identity or individually indexed anonymous object"
        if i in ANNEX_IDS:
            group = "w24025031"
            confidence = "Four adjacent one-story footprints and official four-building count. Individual A–D labels unresolved."
        if parent != i:
            confidence = "Pinned map parent association"
        if parent == "w431330069":
            confidence += ". Fred Turner is a distinct historic storefront adjoining The Standard on the shared development parcel."
        if i == "w24025431":
            group = "w24025430"
            confidence = "Named separate performance space in Zellerbach Hall complex"
        groups[group].append(i)
        buildings.append({
            "id": i, "identity": "Hearst Field Annex footprint" if i in ANNEX_IDS else name,
            "group": group, "association_evidence": confidence,
            "osm_url": "https://www.openstreetmap.org/" + ("way/" if i[0] == "w" else "relation/") + i[1:].split(".")[0],
            "osm_tags": tags, "frozen_audit": audits[i],
            "integrated_manifest_presence": i in candidate_ids,
            "commons_camera_leads": cat["candidate_files"],
            "camera_screened_stations": cat["camera_screened_stations"],
            "official_photo_receipts": [p for p in receipts if i in p["features"]],
        })

    def project(node):
        return grid.project(node["lon"], node["lat"])

    nodes = {element["id"]: element for element in elements if element["type"] == "node"}
    scenery = {tile: Counter() for tile in tiles}
    selected = {tile: defaultdict(list) for tile in tiles}
    for element in elements:
        tags = element.get("tags", {})
        if element["type"] == "node":
            kinds = [label for test, label in ((tags.get("natural") == "tree", "tree"),
                                              ("entrance" in tags, "entrance")) if test]
            if kinds:
                feature = Point(project(element))
        elif element["type"] == "way":
            kinds = [tags["highway"]] if tags.get("highway") in {"steps", "footway", "pedestrian", "path"} else []
            if kinds and all(key in nodes for key in element["nodes"]):
                feature = LineString([project(nodes[key]) for key in element["nodes"]])
            else:
                continue
        else:
            continue
        if not kinds:
            continue
        for tile, box in boxes.items():
            if box.intersects(feature):
                scenery[tile].update(kinds)
                for kind in kinds:
                    if kind in {"steps", "entrance"}:
                        selected[tile][kind].append(element["type"][0]+str(element["id"]))

    conversion = read(next(NATIVE.glob("Roblox Studio/*/conversion.json")))
    environments = {}
    for tile in tiles:
        counts = Counter()
        for mesh in conversion["meshes"]:
            node = mesh["node"]
            if node.startswith(tile+"_") and not mesh.get("collisionProxy"):
                material = node.split("_", 3)[2]
                if material in {"ground", "foliage", "bark", "concrete", "pavers", "asphalt"}:
                    counts[material] += mesh["faces"]
        terrain_file = NATIVE/GEOMETRY/"terrain"/(tile+".npy")
        terrain = np.load(terrain_file)
        environments[tile] = {
            "osm_intersections": dict(scenery[tile]), "mapped_steps_and_entrance_ids": dict(selected[tile]),
            "native_mesh_triangles_by_node_category": dict(counts),
            "terrain_posts_shape": list(terrain.shape), "terrain_range_m": [float(terrain.min()), float(terrain.max())],
        }

    grade = read(OUT/"apron-grade.json")
    assert grade["native_place_sha256"] == frozen["sha256"]
    prior = read(TRIAL)
    review = {
        "area_id": "18", "covered_ids": ids, "tile_ids": tiles,
        "building_groups": dict(groups), "building_review": buildings,
        "named_substructures": {
            "The Standard": ["w431330069.0", "w1008968284"],
            "The Fred Turner Building": ["w431330066"],
            "Zellerbach Hall": ["w24025430"],
            "Zellerbach Playhouse": ["w24025431"],
        },
        "source_hashes": {str(path): sha(path) for path in [
            frozen_path, catalogue_path, receipt_path, MAP, TRIAL, BASE/"complete"/GEOMETRY/"manifest.json"]},
        "verified_observations": {
            "coverage": {"assigned": len(ids), "native_shell_present": sum(audits[i]["native_shell_nodes"] > 0 for i in ids),
                         "with_independent_facade_faces": sum(audits[i]["independent_facade_faces"] > 0 for i in ids),
                         "official_photo_files_checked": len(receipts)},
            "ground_tree_path_stair_and_entrance_screen": environments,
            "method": "Per-tile intersection of pinned OSM objects, native geometry category counts, terrain grids, and the Chávez metric probes. An object crossing a boundary can count in multiple tiles.",
            "historic_roof_flags": [
                {"id": i, "comparison": audits[i]["historic_roof_comparison"]}
                for i in ids if audits[i]["historic_roof_comparison"]
                and (audits[i]["historic_roof_comparison"].get("mae_m") or 0) >= 2.5],
            "visual_reference_scope": [
                "Eight downloaded campus images were grouped, hash-verified and visually screened. Camera leads are not registered.",
                "The Sproul Hall reference shows a terracotta-colored pitched roof behind the columned plaza frontage. The photo does not establish plane elevations or step tread dimensions.",
                "The Zellerbach photo shows the elevated red upper mass and columned plaza front. The MLK photo shows the upper trellis and glazed entrance level. The Spieker photo shows the pool rather than an exterior wall elevation.",
                "r04_c05 has zero native foliage triangles by node category. Reference images of Sproul Hall and Social Sciences show trees in foreground, but an exact canopy location requires geo-registration and adjacent-tile checks.",
                "Official sources identify the Savio Steps at Sproul Hall and distinct Chávez/MLK levels around Lower Sproul.",
                "Sather Gate is centered in r03_c04, north of the assignment boundary. This review does not propose the neighboring gate or bridge package."
            ],
        },
        "proposed_changes": [{
            "id": "w1363267897-chavez-north-apron", "host_id": "w24025426", "route_id": "w1363267897",
            "scope": "Two northern exterior approach mesh pieces from the accepted Chávez research replay, clipped to r04_c03 and r04_c04. Preserve terrain below and assess proper support, edge and covered-route junction before deployment.",
            "sources": [ACCESS, PLAZA, "https://www.openstreetmap.org/way/1363267897",
                        "research/TRIALS.md (P365–370)", str(TRIAL)],
            "survey": "Fitted from 2021 Alameda County LiDAR. Older near-level heights independently support the elevated layer; classified ground here measures the lower surface.",
            "historical_independent_readback": prior[1],
            "frozen_p516_grade": grade["measurements"][1],
            "southern_control": grade["measurements"][0],
            "decision": "Stage only the northern pair for integration. The southern pieces are included as control data; 2004/2752 probes lie within 2 cm of native surfaces, so avoid layering the southern patch over existing paving.",
            "gates": ["Verify current native shell and collision clearance and walking continuity at both ends.",
                      "Confirm exposed supports or edges against field imagery before material/structural detail.",
                      "Reprobe candidates against the completed integrated package before merge."],
        }],
        "group_sources": {"Hearst Field Annex": ANNEX, "The Standard and Fred Turner Building": CITY,
                          "Sproul/Savio Steps": STAIRS, "Lower Sproul": PLAZA, "Chávez entrances": ACCESS},
        "unresolved_gaps": [
            "Anonymous parcels retain addresses or IDs where no individual real-world building name is supported.",
            "Per-tree crown segmentation, per-stair tread grade, and camera-registered aperture/entrance measurements remain unverified.",
            "The Standard roof offset is a historical-surface comparison and needs construction-date/flight reconciliation before editing.",
            "Sproul Hall's historical roof discrepancy warrants isolated checking against survey strips, roof planes and date-matched visuals.",
            "Apron overlay grading measures height only. Shell, foliage, obstructions, connecting stairs, walkability and integration in the compiling candidate remain untested.",
        ],
        "artifact_paths": [str(OUT/path) for path in [
            "PLAN.md", "grade_aprons.py", "apron-grade.json", "write_review.py", "official-photo-contact.jpg",
            *[piece["artifact"] for result in grade["measurements"] for piece in result["pieces"]]]],
    }
    assert set(ids) == {entry["id"] for entry in buildings} == {i for group in groups.values() for i in group}
    assert len(buildings) == len(ids) and set(environments) == set(tiles)
    assert all(Path(p).is_file() for p in review["artifact_paths"])
    (OUT/"review.json").write_text(json.dumps(review, indent=2, ensure_ascii=False)+"\n")
    print(review["verified_observations"]["coverage"])


if __name__ == "__main__":
    main()
