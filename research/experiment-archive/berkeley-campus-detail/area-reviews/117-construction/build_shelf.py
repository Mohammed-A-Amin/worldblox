"""Pack the survey-supported west shelf segment of MLK Student Union."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, once
from merge_checked_native import (
    additions, field, folder_body, group_bytes, open_mapping, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

OUTPUT = Path(__file__).resolve().parent
DETAIL = OUTPUT.parents[1]
BASE = once(DETAIL / "ground-photo-campus-v14-verified")
CANDIDATE = OUTPUT / "mlk-west-shelf-candidate.rbxlx"
EVIDENCE = OUTPUT.parent / "64" / "review.json"
FEATURE = "w24025428"
NODE = f"r04_c04_{FEATURE}_west_surveyed_shelf"
HOST = f"r04_c04_{FEATURE}_0_0_0_building-wall-finish"
SCALE = .28
THICKNESS = .18
EMBED = .12


def blob(mapping, row):
    group = ET.fromstring(group_bytes(mapping, "Geometry", row["key"]))
    return base64.b64decode("".join(
        chunk.text for chunk in group.findall('Item/Properties/string[@name="Value"]')
    ), validate=True)


def scene_triangles(mapping, row):
    return (geometry_columns(row, blob(mapping, row))[0].astype(float) + row["center"]) * SCALE


def shape(triangles):
    return trimesh.Trimesh(vertices=triangles.reshape(-1, 3),
                           faces=np.arange(triangles.size // 3).reshape(-1, 3), process=False)


def main():
    evidence = json.loads(EVIDENCE.read_text())
    edge = evidence["verification"]["edges"]["w24025428-e0011"]
    frame = edge["frame"]
    fit, = edge["candidates"]
    first, last = fit["start_m"], fit["end_m"]
    depth, top = fit["outward_m"], fit["height_m"]
    basis = np.array([[frame["axis"][0], 0, frame["outward"][0]], [0, 1, 0],
                      [frame["axis"][1], 0, frame["outward"][1]]])
    origin = np.array(evidence["frame"]["origin_east_up_south_m"])
    offset = np.array([frame["start"][0], 0, frame["start"][1]]) - origin

    def scene(points):
        return np.asarray(points) @ basis.T + offset

    def local(points):
        return (points - offset) @ basis

    transform = np.eye(4)
    transform[:3, :3] = basis
    transform[:3, 3] = offset
    mesh = trimesh.creation.box(extents=[last-first, THICKNESS, depth+EMBED])
    mesh.apply_translation([(first+last)/2, top-THICKNESS/2, (depth-EMBED)/2])
    mesh.visual.vertex_colors = np.tile([107, 107, 99, 255], (len(mesh.vertices), 1))
    assert mesh.is_volume
    assert not CANDIDATE.exists()

    with open_mapping(BASE) as base:
        base_sha = sha256(base).hexdigest()
        start, end, meta = field(base, "manifest")
        original_rows = meta["meshes"][:]
        assert meta["metersPerStud"] == SCALE
        wall_row, = [row for row in original_rows if row["node"] == HOST]
        host = shape(scene_triangles(base, wall_row))
        wall_probes = scene([[s, y, depth+.5] for s in np.linspace(first+.02, last-.02, 161)
                             for y in (top-.025, top-THICKNESS/2, top-THICKNESS+.025)])
        hits, indices, _ = host.ray.intersects_location(
            wall_probes, np.tile(-basis[:, 2], (len(wall_probes), 1)), multiple_hits=False
        )
        wall_depths = local(hits)[:, 2]
        visual_contact = (-EMBED+.02 < wall_depths) & (wall_depths < .06)
        contact_stations = np.unique(indices[visual_contact] // 3)
        assert len(contact_stations) >= 4
        assert np.max(np.diff(np.r_[0, contact_stations, 160])) <= 90, contact_stations
        proxy_row, = [row for row in original_rows if row["node"] == f"Collision-{HOST.removesuffix('-wall-finish')}"]
        proxy = shape(scene_triangles(base, proxy_row))
        proxy_hits, proxy_ids, _ = proxy.ray.intersects_location(
            wall_probes, np.tile(-basis[:, 2], (len(wall_probes), 1)), multiple_hits=False
        )
        assert len(set(proxy_ids)) == len(wall_probes)
        assert np.max(np.abs(local(proxy_hits)[:, 2])) < .01
        wall_depths = wall_depths[visual_contact]

        midpoint = scene([[(first+last)/2, top, depth/2]])[0]
        bearing = []
        for row in original_rows:
            if not row.get("walkable"):
                continue
            if np.max(np.abs((np.array(row["center"])*SCALE-midpoint)[[0, 2]])) > 100:
                continue
            triangles = scene_triangles(base, row)
            plan = local(triangles)[:, :, [0, 2]]
            overlaps = ((plan.min(axis=1) <= [last, depth]) &
                        (plan.max(axis=1) >= [first, .08])).all(axis=1)
            if overlaps.any():
                bearing.append(triangles[overlaps])
        floor = shape(np.concatenate(bearing))
        toe = scene([[s, top-.001, d] for s in np.linspace(first+.02, last-.02, 17)
                     for d in np.linspace(.08, depth-.02, 7)])
        floor_hits, floor_ids, _ = floor.ray.intersects_location(
            toe, np.tile([0, -1, 0], (len(toe), 1)), multiple_hits=False
        )
        clearances = top-THICKNESS-local(floor_hits)[:, 1]
        print("wall", len(indices), float(min(wall_depths)), float(max(wall_depths)),
              "floor", len(floor_ids), len(toe), float(min(clearances)), float(max(clearances)), flush=True)
        assert len(set(floor_ids)) == len(toe) and min(clearances) > 2.25

        geometry = ET.Element("Geometry")
        images = ET.Element("Images")
        extents, = pack_node(transform, mesh, {"vertex_colors": mesh.visual.vertex_colors},
                             np.zeros(3), SCALE, geometry, images, meta, NODE, None)
        row = meta["meshes"][-1]
        row["walkable"] = False
        assert row["maps"] == {} and not len(images)
        assert np.all(extents[0] >= meta["bounds"][0]) and np.all(extents[1] <= meta["bounds"][1])
        meta["triangles"] += len(mesh.faces)
        group, = list(geometry)
        addition = ET.tostring(group, encoding="utf-8")
        insertion = folder_body(base, "Geometry")
        edits = [(start, end, serialized(meta)), (insertion, insertion, addition)]
        write_with_edits(base, CANDIDATE, edits)
        try:
            with open_mapping(CANDIDATE) as candidate:
                digest = sha256(candidate).hexdigest()
                _, _, actual = field(candidate, "manifest")
                _, _, original = field(base, "manifest")
                _, groups, image_changes, selected = additions(
                    original.copy() | {"meshes": original["meshes"][:]}, original, actual,
                    base, base, candidate, {"nodes": f"^{re.escape(NODE)}$", "key": "117"}
                )
                assert len(groups) == len(selected) == 1 and not image_changes
                assert actual == meta
                source_cursor = output_cursor = 0
                for a, b, replacement in sorted(edits) + [(len(base), len(base), b"")]:
                    for pos in range(source_cursor, a, 4 << 20):
                        size = min(a-pos, 4 << 20)
                        out = output_cursor + pos-source_cursor
                        assert base[pos:pos+size] == candidate[out:out+size]
                    output_cursor += a-source_cursor
                    assert candidate[output_cursor:output_cursor+len(replacement)] == replacement
                    output_cursor += len(replacement)
                    source_cursor = b
                assert output_cursor == len(candidate)
                expected = trimesh.transform_points(mesh.vertices, transform)[mesh.faces]
                if np.linalg.det(basis) < 0:
                    expected = expected[:, ::-1]
                error = float(np.max(np.abs(scene_triangles(candidate, row) - expected)))
                assert error < .00002
        except BaseException:
            CANDIDATE.unlink()
            raise

    west_photo = next(photo for photo in evidence["photos"] if "west side" in photo["alt"])
    east_photo = next(photo for photo in evidence["photos"] if "east entrance" in photo["alt"])
    receipt = {
        "status": "verified_native_candidate", "feature": FEATURE,
        "base": str(BASE), "base_sha256": base_sha,
        "candidate": str(CANDIDATE), "candidate_sha256": digest,
        "patch": str(CANDIDATE), "sha256": digest,
        "nodes": f"^{NODE}$", "affected_nodes": [NODE], "recipe_keys": [],
        "native_node": NODE, "native_mesh_key": row["key"], "triangles": row["faces"],
        "sources": {"area_review": str(EVIDENCE), "west_photo": west_photo, "east_photo": east_photo,
                    "lidar": evidence["verification"]["datasets"],
                    "primary_survey_url": evidence["verification"]["primary_survey_url"],
                    "mapped_building": "https://www.openstreetmap.org/way/24025428"},
        "observations": {"edge": frame["id"], "station_range_m": [first, last],
                         "projection_from_edge_m": depth, "top_navd88_m": top,
                         "thickness_inferred_m": THICKNESS, "survey_fit": fit,
                         "survey_frame": frame, "origin_east_up_south_m": origin.tolist()},
        "physical_contact": {"host_wall": HOST, "host_wall_rays": len(wall_depths),
                             "host_visual_support_stations_m": np.linspace(first+.02, last-.02, 161)[contact_stations].tolist(),
                             "host_collision_proxy_plane_rays": len(proxy_ids),
                             "wall_depth_range_m": [float(min(wall_depths)), float(max(wall_depths))],
                             "back_embed_from_edge_m": EMBED,
                             "minimum_wall_overlap_m": float(min(wall_depths)+EMBED),
                             "clearance_rays": len(floor_ids),
                             "clearance_to_packed_collision_m": [float(min(clearances)), float(max(clearances))]},
        "verification": {"decoded_max_position_error_m": error, "meters_per_stud": SCALE,
                         "merge_additions_check": selected, "closed_volume": True,
                         "out_of_scope_bytes_identical": True, "visual_only": True,
                         "studio_run": False},
        "held": ["East entrance and ramp registration, west glazing endpoints and brackets, full shelf endpoints.",
                 "The photograph informs the shallow fascia profile and color. The supported survey interval supplies placement; the exact photographed bay and assembly thickness are unconfirmed."],
    }
    (OUTPUT / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(digest, error)


if __name__ == "__main__":
    main()
