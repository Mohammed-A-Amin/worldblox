"""Build and verify the Hearst entrance overlay on the frozen v14 native place."""
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    apply_layout, field, folder_body, group_bytes, index_layout, layout,
    open_mapping, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node


OUT = Path(__file__).resolve().parent
BASE = next((OUT.parents[1] / "ground-photo-campus-v14-verified").rglob("*.rbxlx"))
CANDIDATE = OUT / "Sutardja Dai Hall - Hearst Entrance.rbxlx"
FEATURE = "w24024350"
WALL = FEATURE + "-0-14"
HOST = "r00_c05_" + FEATURE + "_0_0_0_building"
NODE = HOST + "-hearst-entrance"
START = np.array([-58.62454051, -342.5720392])
END = np.array([-30.1173358, -350.6080078])
ALONG = (END - START) / np.linalg.norm(END - START)
NORTH = np.array([ALONG[1], -ALONG[0]])
SCALE = .28
DOOR_BOTTOM = 50.60
HOOD_BOTTOM = 53.04
GLASS = (68, 95, 101, 255)
DARK_GLASS = (49, 68, 73, 255)
ALUMINUM = (142, 144, 135, 255)
MULLION = (102, 110, 107, 255)
HOOD = (125, 137, 144, 255)
STOCK = {f"facade-{WALL}-{bay}-0" for bay in (8, 9)}


def native_triangles(mapping, row):
    arrays = ET.Element("Geometry")
    arrays.append(ET.fromstring(group_bytes(mapping, "Geometry", row["key"])))
    positions = geometry_columns(row, virtual_blobs(arrays)[row["key"]])[0]
    return (positions + row["center"]) * SCALE


def frame_triangles(triangles):
    relative = triangles[..., [0, 2]] - START
    return np.stack((relative @ ALONG, triangles[..., 1], relative @ NORTH), axis=-1)


def intersect(triangles, point, axes):
    a, b, c = np.moveaxis(triangles[..., axes], 1, 0)
    edges = np.stack((b - a, c - a), axis=-1)
    valid = np.abs(np.linalg.det(edges)) > 1e-7
    weights = np.linalg.solve(edges[valid], (point - a[valid])[..., None])[..., 0]
    hits = (weights.min(axis=1) >= -1e-7) & (weights.sum(axis=1) <= 1.0000001)
    heights = triangles[valid][:, :, ({0, 1, 2} - set(axes)).pop()]
    return heights[hits, 0] + np.sum(weights[hits] * (heights[hits, 1:] - heights[hits, :1]), axis=1)


def build_mesh(ground):
    pieces = []

    def add(part, x, y, depth, color):
        part.vertices += (x, y, depth)
        part.vertices[:, [0, 2]] = (START + part.vertices[:, :1] * ALONG
                                    + part.vertices[:, 2:] * NORTH)
        part.faces = part.faces[:, ::-1]
        part.visual.vertex_colors = color
        pieces.append(part)

    def block(x0, x1, y0, y1, d0, d1, color):
        low = np.array([x0, y0, d0])
        high = np.array([x1, y1, d1])
        add(trimesh.creation.box(extents=high-low), *((low+high)/2), color)

    # The curtain wall has a lower stair-side section and a level door threshold.
    left, right = 23.2, 29.38
    top = 54.35
    sill, left_jamb, right_jamb = 49.72, 25.21, 29.10
    door_head = 52.86
    block(left, left_jamb, sill, top, -.09, .09, GLASS)
    block(left_jamb, right_jamb, DOOR_BOTTOM-.07, door_head, -.09, .095, DARK_GLASS)
    block(left_jamb, right_jamb, door_head, top, -.09, .09, GLASS)
    block(right_jamb, right, DOOR_BOTTOM-.14, top, -.09, .09, GLASS)
    for x in (left+.035, 24.25, left_jamb, right_jamb, right-.035):
        bottom = sill if x <= left_jamb else DOOR_BOTTOM-.07
        block(x-.035, x+.035, bottom, top, .085, .155, MULLION)
    for y in (51.25, door_head):
        end = left_jamb if y < door_head else right
        block(left, end, y-.035, y+.035, .085, .155, MULLION)
    block(left, right, top-.07, top, .06, .15, MULLION)

    # Two paired doors with a wider center stile, kick rails and metal pull bars.
    for x in (25.27, 26.20, 27.16, 28.10, 29.04):
        half_width = .065 if x == 27.16 else .040
        block(x-half_width, x+half_width, DOOR_BOTTOM, door_head, .09, .174, ALUMINUM)
    for y, h in ((DOOR_BOTTOM, .18), (51.63, .045), (door_head-.09, .09)):
        block(25.24, 29.08, y, y+h, .09, .174, ALUMINUM)
    for x in (26.09, 26.31, 27.99, 28.21):
        block(x-.016, x+.016, 51.52, 51.82, .165, .225, ALUMINUM)

    # Flat projecting hood. Three round posts meet its underside and local grade.
    block(25.02, 29.29, HOOD_BOTTOM, HOOD_BOTTOM+.17, -.10, 1.03, HOOD)
    block(25.00, 29.31, HOOD_BOTTOM+.13, HOOD_BOTTOM+.22, .95, 1.065, ALUMINUM)
    feet = []
    for x in (25.13, 27.16, 29.19):
        grade = ground(x, .89)
        bottom = grade - .085
        top = HOOD_BOTTOM + .035
        post = trimesh.creation.cylinder(radius=.085, height=top-bottom, sections=16)
        add(post, x, (top+bottom)/2, .89, ALUMINUM)
        feet.append({"station_m": x, "depth_m": .89, "ground_y_m": grade,
                     "post_bottom_y_m": bottom, "post_top_y_m": top})
    return trimesh.util.concatenate(pieces), feet


def build():
    with open_mapping(BASE) as original:
        manifest_start, manifest_end, manifest = field(original, "manifest")
        rows = manifest["meshes"]
        assert manifest["metersPerStud"] == SCALE
        assert not any(row["node"] == NODE for row in rows)
        shell, = [row for row in rows if row["node"] == HOST + "-wall-finish"]
        collider, = [row for row in rows if row["node"] == "Collision-" + HOST]
        wall = frame_triangles(native_triangles(original, collider))
        finish = frame_triangles(native_triangles(original, shell))
        assert all(np.min(np.linalg.norm(wall[:, :, [0, 2]] - [s, 0], axis=2)) < .001
                   for s in (0, np.linalg.norm(END - START)))

        tile_surfaces = [
            row for row in rows
            if row["node"].startswith(("r00_c05_ground", "r00_c05_concrete", "r00_c05_asphalt"))
            and row.get("walkable")
        ]
        surfaces = np.concatenate([
            frame_triangles(native_triangles(original, row)) for row in tile_surfaces
        ])
        close = ((surfaces[..., 0].max(axis=1) >= 22) &
                 (surfaces[..., 0].min(axis=1) <= 30) &
                 (surfaces[..., 2].max(axis=1) >= 0) &
                 (surfaces[..., 2].min(axis=1) <= 2))
        local_ground = surfaces[close]

        def ground(station, depth):
            values = intersect(local_ground, [station, depth], (0, 2))
            assert len(values), (station, depth)
            return float(values.max())

        mesh, feet = build_mesh(ground)
        attachment = {}
        for station in (25.10, 26.2, 27.16, 28.6, 29.22):
            z = intersect(wall, [station, HOOD_BOTTOM+.08], (0, 1))
            finish_above = intersect(finish, [station, 54.10], (0, 1))
            assert np.any(np.abs(finish_above) < .08), (station, finish_above)
            nearby = z[(z > -.10) & (z < .08)]
            assert len(nearby), (station, z)
            attachment[str(station)] = float(nearby.max())
        clearance = min(HOOD_BOTTOM-ground(s, d)
                        for s in np.linspace(25.02, 29.29, 23)
                        for d in (.1, .5, 1.03))
        assert clearance >= 2.3, clearance
        threshold = [ground(float(s), .20) for s in np.linspace(25.27, 29.04, 13)]
        assert min(threshold) > DOOR_BOTTOM-.38 and max(threshold) < DOOR_BOTTOM+.12
        assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0

        stock = index_layout(layout(original))
        assert all(stock[key][1]["feature"] == FEATURE and stock[key][1]["wall"] == WALL
                   for key in STOCK)
        edits = apply_layout(original, {key: (stock[key], None) for key in STOCK})
        arrays = ET.Element("Geometry")
        images = ET.Element("Images")
        packed = {**manifest, "meshes": list(rows)}
        extents = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors},
                            np.zeros(3), SCALE, arrays, images, packed, NODE, None)
        addition, = packed["meshes"][len(rows):]
        low, high = extents[0]
        assert np.all(low >= packed["bounds"][0]) and np.all(high <= packed["bounds"][1])
        assert not len(images) and not addition["maps"]
        addition["walkable"] = False
        packed["triangles"] += addition["faces"]
        assert addition["faces"] == len(mesh.faces)
        assert original.find(b'<string name="Name">'+addition["key"].encode()+b'</string>') < 0
        at = folder_body(original, "Geometry")
        edits += [(manifest_start, manifest_end, serialized(packed)),
                  (at, at, ET.tostring(arrays[0], encoding="utf-8"))]
        candidate_hash = sha256()
        base_hash = sha256()
        collision_hash = sha256(group_bytes(original, "Geometry", collider["key"])).hexdigest()

        write_with_edits(original, CANDIDATE, edits)
        with open_mapping(CANDIDATE) as candidate:
            # Prove exact byte equality outside the three edits while hashing both files.
            before = after = 0
            for start, end, replacement in sorted(edits) + [(len(original), len(original), b"")]:
                for a in range(before, start, 4 << 20):
                    base_chunk = original[a:min(start, a+(4 << 20))]
                    candidate_chunk = candidate[after:after+len(base_chunk)]
                    assert base_chunk == candidate_chunk
                    base_hash.update(base_chunk)
                    candidate_hash.update(candidate_chunk)
                    after += len(base_chunk)
                assert candidate[after:after+len(replacement)] == replacement
                base_hash.update(original[start:end])
                candidate_hash.update(replacement)
                before = end
                after += len(replacement)
            assert after == len(candidate)
            assert field(candidate, "manifest")[2] == packed
            actual_layout = index_layout(layout(candidate))
            assert actual_layout == {key: val for key, val in stock.items() if key not in STOCK}
            blob = group_bytes(candidate, "Geometry", addition["key"])
            element = ET.Element("Geometry")
            element.append(ET.fromstring(blob))
            xyz, normals, _, colors = geometry_columns(addition, virtual_blobs(element)[addition["key"]])
            decoded = (xyz + addition["center"]) * SCALE
            error = float(np.abs(decoded - mesh.triangles).max())
            assert error < 2e-5 and np.array_equal(colors, mesh.visual.vertex_colors[mesh.faces])
            cross = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
            assert np.all(np.einsum("ij,ij->i", cross, normals[:, 0]) > 0)

    receipt = {
        "status": "native_mesh_verified",
        "feature_id": FEATURE,
        "wall_id": WALL,
        "base_path": str(BASE),
        "base_sha256": base_hash.hexdigest(),
        "candidate_path": str(CANDIDATE),
        "candidate_sha256": candidate_hash.hexdigest(),
        "native_node": NODE,
        "affected_node_names": [NODE],
        "added_geometry_keys": [addition["key"]],
        "retired_procedural_child_ids": sorted(STOCK),
        "recipe_keys": sorted(STOCK),
        "sources": {
            "court_location_and_form": "https://digicoll.lib.berkeley.edu/record/133168/files/EECS-2013-158.pdf#page=48",
            "door_and_hood_closeup": "https://cbe.berkeley.edu/wp-content/uploads/2019/04/Raftery-CostResponsiveReset-May2017.pdf#page=15",
            "entrance_access": "https://citris-uc.org/about/sutardja-dai-hall/visitor-information/",
            "wall_and_grade": f"v14 packed {collider['key']}, {shell['key']} and r00_c05 native walkable ground and paving"
        },
        "observations": [
            "Archive figure 37 looks south toward the recessed court return, with the NanoLab wing on the east and Blum Hall on the west.",
            "The close-up shows the entrance near the east return, paired glazed double doors, three round posts supporting a slim metal hood, and curtain-wall glazing descending on the west side."
        ],
        "assembled_wall_endpoints_east_south_m": [START.tolist(), END.tolist()],
        "glass_station_m": [23.2, 29.38],
        "two_pair_door_group_width_m": 3.83,
        "door_threshold_y_m": DOOR_BOTTOM,
        "hood_projection_m": 1.065,
        "physical_contact": {
            "hood_host_wall_depth_m_by_station": attachment,
            "post_contact": feet,
            "minimum_sampled_hood_clearance_m": clearance,
            "sampled_grade_at_door_y_m": [min(threshold), max(threshold)],
            "host_collision_group_sha256": collision_hash,
            "collision_and_terrain_payloads_byte_identical": True,
        },
        "verification": {
            "command": "python -B build_candidate.py with the provided environment",
            "faces": addition["faces"],
            "all_other_bytes_identical": True,
            "row_scope_and_native_manifest_readback": True,
            "positive_packed_winding_and_matching_opaque_colors": True,
            "max_native_vertex_readback_error_m": error,
            "walkable": False,
            "studio_runtime": "unrun by request",
        },
        "limitations": [
            "Photo-scaled station, door dimensions and hood depth are estimates. Packed geometry supplies wall and grade controls.",
            "The doors are closed exterior relief over the original collision shell. The grade rises toward the return and the flat display threshold sits slightly above some native approach samples.",
            "The adjacent stair court, broader upper fascia, signage and glass transparency are held."
        ],
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    build()
