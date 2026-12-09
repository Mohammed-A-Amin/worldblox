"""Verify reconstructed landmark geometry in the actual packed Roblox place."""

import argparse
import base64
from hashlib import file_digest
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns, once, read
from native_landmarks import CAMPANILE, SOUTH_HALL, WHEELER
from worldblox.export import write_json
from worldblox.grid import METERS_PER_STUD


def landmark_geometry(build):
    root = children_by_name(ET.parse(once(build)).getroot())
    storage = children_by_name(root["ReplicatedStorage"])
    payload = children_by_name(storage["WorldbloxPreview"])
    manifest = json.loads(payload["manifest"].findtext("Properties/string[@name='Value']"))
    blobs = children_by_name(payload["Geometry"])
    origin = np.asarray(read(build / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
    geometry = {}
    for info in manifest["meshes"]:
        node = info["node"]
        authored = any(f"_{fid}_landmark_" in node for fid in (SOUTH_HALL, WHEELER))
        if not (f"_{CAMPANILE}_" in node or authored
                or (f"_{WHEELER}_" in node and node.endswith("_mapped_doors"))):
            continue
        # Published source components in this experiment all fit a single native chunk.
        if node in geometry:
            raise ValueError(f"Unexpected extra chunk for landmark component {node}")
        chunks = children_by_name(blobs[info["key"]])
        data = base64.b64decode("".join(chunk.findtext("Properties/string[@name='Value']")
                                        for _, chunk in sorted(chunks.items())), validate=True)
        points, _, uv, *_ = geometry_columns(info, data)
        world = (points + info["center"]) * METERS_PER_STUD + origin
        geometry[node] = {"point_m": world, "uv": uv, "walkable": info["walkable"], "maps": info["maps"]}
    return geometry


def as_mesh(triangles):
    vertices = triangles.reshape(-1, 3)
    return trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=True)


def verify_clock_attachment(parts, clock, review_dir):
    """Measure the archived marks and spindle-to-hand contacts after native packing."""
    asset = review_dir / "campanile-clock.glb"
    with asset.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != clock["source_sha256"]:
            raise ValueError("Clock source does not match the generation receipt")
    review = read(review_dir / "campanile-clock.json")
    original = trimesh.load_mesh(asset, process=False)
    original_world = original.triangles + review["transform_translation_to_absolute_east_up_south_m"]
    output = parts[clock["node"]]["point_m"]
    preserved = output[:len(original_world)]
    np.testing.assert_allclose(preserved, original_world, rtol=0, atol=2e-6)

    shaft = as_mesh(parts[clock["node"].removesuffix("_clock") + "_granite"]["point_m"])
    numerals = 0
    hands = []
    for component in as_mesh(preserved).split(only_watertight=True):
        inside = shaft.contains(component.vertices)
        if inside.any() and not inside.all():
            numerals += 1
        elif not inside.any() and len(component.faces) == 8:
            hands.append(component)
    hubs = as_mesh(output[len(preserved):]).split(only_watertight=True)
    assert len(hubs) == 4 and len(hands) == 8 and numerals == 112
    attached = set()
    for hub in hubs:
        contacts = set()
        inside = shaft.contains(hub.vertices)
        assert inside.any() and not inside.all()
        for i, hand in enumerate(hands):
            if np.any(hand.bounds[1] <= hub.bounds[0]) or np.any(hub.bounds[1] <= hand.bounds[0]):
                continue
            overlap = trimesh.boolean.intersection([hub, hand], engine="manifold")
            if overlap.is_volume and overlap.volume > 1e-7:
                contacts.add(i)
        assert len(contacts) == 2 and not contacts & attached
        attached.update(contacts)
    return {"preserved_source_triangles": len(preserved),
            "maximum_packed_xyz_delta_m": float(np.max(abs(preserved - original_world))),
            "numeral_strokes_crossing_shaft": numerals, "packed_spindles": len(hubs),
            "hands_attached_to_spindle": len(attached)}


def grade(baseline, build, south_hall, clock_review=None):
    old = landmark_geometry(baseline)
    candidate = landmark_geometry(build)
    receipt = read(build / "Generation evidence.json")
    with once(build).open("rb") as stream:
        place_sha256 = file_digest(stream, "sha256").hexdigest()
    assert place_sha256 == receipt["studio_places"][0]["sha256"]
    refinements = receipt["campus_refinement"]
    evidence = refinements["native_landmarks"]
    missing = set(evidence["inserted_nodes"]) - candidate.keys()
    if missing:
        raise ValueError(f"Missing packed landmark components: {sorted(missing)}")
    if not all(candidate[node]["walkable"] for node in evidence["walkable_nodes"]):
        raise ValueError("A landmark collision surface is missing from the packed place")

    door = np.asarray(evidence["wheeler_south_wall"]["door_east_south_m"])
    before_door = next(node for node in old if f"_{WHEELER}_" in node and node.endswith("_mapped_doors"))
    old_points = old[before_door]["point_m"]
    south_door = (np.linalg.norm(old_points[..., [0, 2]] - door, axis=-1) < 1.5).all(axis=1)
    assert int(south_door.sum()) == evidence["wheeler_replaced_door_triangles"][before_door]
    np.testing.assert_allclose(candidate[before_door]["point_m"], old_points[~south_door], rtol=0, atol=1e-5)

    model = read(south_hall / "manifest.json")
    source = trimesh.load_scene(south_hall / model["assembly"], process=False)
    maximum_xyz_delta = 0.
    for node, part in candidate.items():
        if f"_{SOUTH_HALL}_landmark_" not in node:
            continue
        source_node = node.split("_landmark_", 1)[1]
        transform, key = source.graph[source_node]
        mesh = source.geometry[key]
        expected = (trimesh.transform_points(mesh.vertices, transform)[mesh.faces]
                    + model["origin_east_up_south_m"])
        difference = float(np.max(abs(part["point_m"] - expected)))
        maximum_xyz_delta = max(maximum_xyz_delta, difference)
        np.testing.assert_allclose(part["point_m"], expected, rtol=0, atol=2e-6)
        uv = mesh.visual.uv.copy()
        uv[:, 1] = 1 - uv[:, 1]
        np.testing.assert_array_equal(part["uv"], uv[mesh.faces])
        assert "ColorMap" in part["maps"]

    def tower_peak(scene):
        return max(float(v["point_m"][:, :, 1].max()) for n, v in scene.items() if f"_{CAMPANILE}_" in n)

    fit = Path(__file__).resolve().parents[1] / "campanile-views/fit.json"
    target = read(fit)["tower"]["finial_tip"]["world_east_north_navd88_m"][2]
    actual_tip = tower_peak(candidate)
    np.testing.assert_allclose(actual_tip, target, rtol=0, atol=2e-6)
    result = {
        "verified_place_sha256": place_sha256,
        "landmark_nodes": evidence["mesh_counts"],
        "south_hall_max_source_xyz_delta_m": maximum_xyz_delta,
        "south_hall_uvs_exact": True,
        "campanile_tip_navd88_m": {"registered": target, "baseline": tower_peak(old), "refined": actual_tip},
        "wheeler_south_generic_door_triangles_removed": int(south_door.sum()),
        "wheeler_north_door_positions_match": True,
    }
    if clock := refinements.get("campanile_clock"):
        points = candidate[clock["node"]]["point_m"]
        span = float(np.ptp(points[:, :, 1]))
        np.testing.assert_allclose(span, clock["source_face_diameter_m"], rtol=0, atol=.003)
        assert len(points) == clock["triangles"]
        result["campanile_clock"] = {"native_numeral_span_m": span, "triangles": len(points),
                                    "hands_supported": clock["hands_attached_by_spindle"]}
        if clock_review is not None:
            result["campanile_clock"].update(verify_clock_attachment(candidate, clock, clock_review))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("south_hall", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clock-review", type=Path)
    args = parser.parse_args()
    receipt = grade(args.baseline, args.candidate, args.south_hall, args.clock_review)
    write_json(args.output, receipt)
    print(receipt)


if __name__ == "__main__":
    main()
