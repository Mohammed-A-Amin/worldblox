"""Build one merge-scoped native BAMPFA outdoor screen from the immutable v16 place."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
from xml.parsers import expat
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import once
from merge_checked_native import (
    additions, apply_layout, field, folder_body, group_bytes, index_layout,
    layout, open_mapping, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

HERE = Path(__file__).resolve().parent
DETAIL = HERE.parents[1]
ROOT = DETAIL.parents[1]
BASE_BUILD = DETAIL / "ground-photo-campus-v16-verified"
BASE = once(BASE_BUILD)
OUTPUT = HERE / "BAMPFA Addison Outdoor Screen.rbxlx"
FEATURE = "w1554386339"
HOST = f"r03_c00_{FEATURE}_0_0_0_building-wall-finish"
COLLISION_HOST = "Collision-" + HOST.removesuffix("-wall-finish")
NODE = f"r03_c00_{FEATURE}_addison_outdoor_screen"
RECIPES = tuple(f"facade-{FEATURE}-0-1-{i}-1" for i in (1, 2))
REPLAY = runpy.run_path(str(HERE.parent / "126-construction/rebuild_cory.py"))
SCALE = 0.28

# Survey-registered footprint vertices taken from the packed museum shell.
WEST = np.array([-722.9128, 51.3902])
EAST = np.array([-707.8498, 48.6820])
AXIS = (EAST - WEST) / np.linalg.norm(EAST - WEST)
OUTWARD = np.array([AXIS[1], -AXIS[0]])
LEFT = 1.55
WIDTH = 30 * .3048
HEIGHT = WIDTH * 9 / 16
BOTTOM = 7.70


def mesh_from(row, mapping):
    return REPLAY["decoded_mesh"](row, mapping, np.zeros(3))


def world(station, elevation, depth):
    xy = WEST + station * AXIS + depth * OUTWARD
    return [xy[0], elevation, xy[1]]


def rounded_panel(left, right, bottom, top, inner, outer, radius, rgb):
    """Extrude a rounded rectangle in the wall frame with a colored, closed shell."""
    corners = [(right-radius, top-radius), (left+radius, top-radius),
               (left+radius, bottom+radius), (right-radius, bottom+radius)]
    angles = np.pi / 2 * np.arange(4)
    outline = np.concatenate([
        center + radius * np.column_stack((np.cos(arc), np.sin(arc)))
        for center, start in zip(corners, angles)
        for arc in [np.linspace(start, start + np.pi / 2, 5)]
    ])
    triangles = [[0, i, i+1] for i in range(1, len(outline)-1)]
    mesh = trimesh.creation.extrude_triangulation(outline, triangles, outer - inner)
    mesh.vertices = np.array([world(u, v, z+inner) for u, v, z in mesh.vertices])
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_volume:
        raise ValueError("Screen component is not an oriented solid")
    mesh.visual.vertex_colors = [*rgb, 255]
    return mesh


def screen():
    right, top = LEFT + WIDTH, BOTTOM + HEIGHT
    return trimesh.util.concatenate([
        rounded_panel(LEFT-.26, right+.26, BOTTOM-.28, top+.43,
                      -.18, .16, .32, (124, 130, 132)),
        rounded_panel(LEFT-.12, right+.12, BOTTOM-.12, top+.12,
                      .10, .213, .14, (25, 27, 29)),
        rounded_panel(LEFT, right, BOTTOM, top,
                      .19, .228, .105, (43, 47, 49)),
    ])


def rays(mesh, starts, direction):
    hits, idx, _ = mesh.ray.intersects_location(
        starts, np.tile(direction, (len(starts), 1)), multiple_hits=False,
    )
    if len(idx) != len(starts):
        raise ValueError(f"Expected complete geometric support, got {len(idx)}/{len(starts)}")
    return hits[np.argsort(idx)]


def verify_contact(wall_finish, host, candidate, terrain):
    outward = np.array([OUTWARD[0], 0, OUTWARD[1]])
    stations = np.linspace(LEFT+.2, LEFT+WIDTH-.2, 13)
    heights = np.linspace(BOTTOM+.25, BOTTOM+HEIGHT-.25, 5)
    starts = np.array([world(u, v, 1.) for u in stations for v in heights])
    host_hits = rays(host, starts, -outward)
    # The rendered window cutouts interrupt the middle. Check both continuous
    # casing rails against the rendered wall and all stations against its shell.
    rail_starts = np.array([
        world(u, y, 1.) for u in stations for y in (BOTTOM-.15, BOTTOM+HEIGHT+.21)
    ])
    rail_hits = rays(wall_finish, rail_starts, -outward)
    rail_offsets = (rail_hits - rail_starts) @ outward + 1.
    if np.max(np.abs(rail_offsets)) > .03:
        raise ValueError("Casing rails do not register to the rendered wall")
    screen_front = rays(candidate, starts, -outward)
    # From within the host, the first screen hit must be the buried back of the casing.
    behind = starts - 1.5*outward
    screen_back = rays(candidate, behind, outward)
    overlap = (host_hits - screen_back) @ outward
    proud = (screen_front - host_hits) @ outward
    ground_starts = np.array([world(u, 30., .228) for u in stations])
    grade = rays(terrain, ground_starts, [0, -1, 0])[:, 1]
    clearance = BOTTOM - .28 - grade.max()
    if overlap.min() < .09 or proud.min() < .10 or clearance < 1.0:
        raise ValueError("Screen does not straddle the host wall above local grade")
    return {
        "host_node": HOST, "collision_shell_node": COLLISION_HOST,
        "attachment_probes": len(starts), "rendered_wall_rail_probes": len(rail_starts),
        "maximum_rail_plane_error_m": float(np.max(np.abs(rail_offsets))),
        "casing_overlap_into_host_m": [float(overlap.min()), float(overlap.max())],
        "screen_projection_from_host_m": [float(proud.min()), float(proud.max())],
        "minimum_casing_clearance_above_terrain_m": float(clearance),
    }


def check_bytes_and_xml(base, candidate, edits):
    """Check unchanged spans and reopen the whole XML in the same read pass."""
    base_hash, output_hash = sha256(), sha256()
    parser = expat.ParserCreate()
    src_at = out_at = 0
    for start, stop, replacement in sorted([*edits, (len(base), len(base), b"")]):
        for pos in range(src_at, start, 4 << 20):
            source = base[pos:min(start, pos + (4 << 20))]
            result = candidate[out_at:out_at+len(source)]
            if source != result:
                raise ValueError(f"Out-of-scope XML change at base offset {pos}")
            base_hash.update(source)
            output_hash.update(result)
            parser.Parse(result, False)
            out_at += len(result)
        base_hash.update(base[start:stop])
        result = candidate[out_at:out_at+len(replacement)]
        if result != replacement:
            raise ValueError("Candidate splice did not round-trip")
        output_hash.update(result)
        parser.Parse(result, False)
        src_at = stop
        out_at += len(result)
    if out_at != len(candidate):
        raise ValueError("Unexpected trailing candidate bytes")
    parser.Parse(b"", True)
    return base_hash.hexdigest(), output_hash.hexdigest()


def survey_controls():
    manifest = BASE_BUILD / "Rebuilt/geometry/manifest.json"
    origin = np.array(json.loads(manifest.read_text())["assembled_origin_east_up_south_m"])
    records = []
    for period in ("primary", "reference"):
        path = ROOT / f".cache/return-roofs-campus/{FEATURE}-{period}.npy"
        cloud = np.load(path)
        offset = cloud[:, :2] - origin[[0, 2]] - WEST
        station, depth = offset @ AXIS, offset @ OUTWARD
        # Roof shots in a strip immediately behind the screen, above its top.
        roof = cloud[(station > LEFT-.5) & (station < LEFT+WIDTH+.5)
                     & (depth > -3) & (depth < 0)
                     & (cloud[:, 2] > origin[1]+BOTTOM+HEIGHT)]
        if len(roof) < 3:
            raise ValueError(f"Too few {period} roof controls near the screen")
        records.append({
            "path": str(path), "sha256": sha256(path.read_bytes()).hexdigest(),
            "roof_samples": len(roof), "roof_range_m": [float(roof[:, 2].min()),
                                                       float(roof[:, 2].max())],
        })
    return records


def build(pending):
    lidar = survey_controls()
    expected = screen()
    with open_mapping(BASE) as source:
        start, stop, before = field(source, "manifest")
        if before["metersPerStud"] != SCALE:
            raise ValueError("Unexpected native scale")
        original = {r["node"]: r for r in before["meshes"] if r["node"] in {HOST, COLLISION_HOST}}
        terrain_rows = [r for r in before["meshes"] if r["node"] == "r03_c00_ground"]
        manifest = deepcopy(before)
        arrays, images = ET.Element("Geometry"), ET.Element("Images")
        bounds = pack_node(np.eye(4), expected, {"vertex_colors": expected.visual.vertex_colors},
                           np.zeros(3), SCALE, arrays, images, manifest, NODE, "r03_c00")
        if len(bounds) != 1 or np.any(bounds[0][0] < before["bounds"][0]) or np.any(
            bounds[0][1] > before["bounds"][1]
        ):
            raise ValueError("Unexpected mesh chunk count or campus extent")
        row = manifest["meshes"][-1]
        row["walkable"] = False
        manifest["triangles"] += row["faces"]
        if any(r["key"] == row["key"] for r in before["meshes"]):
            raise ValueError("Packed mesh key collision")
        placements = index_layout(layout(source))
        changes = {key: (placements[key], None) for key in RECIPES}
        if any(item[0][1]["kit"] != "Inset-Ribbon" or item[0][1]["feature"] != FEATURE
               or item[0][1]["wall"] != f"{FEATURE}-0-1" for item in changes.values()):
            raise ValueError("Expected generic ribbons on the selected facade bay")
        insertion = folder_body(source, "Geometry")
        edits = apply_layout(source, changes)
        edits.extend([(start, stop, serialized(manifest)),
                      (insertion, insertion, ET.tostring(arrays[0], encoding="utf-8"))])
        write_with_edits(source, pending, edits)

        with open_mapping(pending) as out:
            base_hash, candidate_hash = check_bytes_and_xml(source, out, edits)
            spec = {
                "key": "bampfa-addison-outdoor-screen", "baseline": str(BASE),
                "patch": str(OUTPUT), "patch_sha256": candidate_hash,
                "nodes": f"^{NODE}$", "placements": f"^(?:{'|'.join(RECIPES)})$",
            }
            reopened = field(out, "manifest")[2]
            if reopened != manifest or scoped_ids(placements, out, spec["placements"]) != changes:
                raise ValueError("Reopened manifest or placement edits differ from expected")
            _, incoming, new_images, transfer = additions(
                deepcopy(before), before, reopened, source, source, out, spec,
            )
            if len(incoming) != 1 or len(transfer) != 1 or new_images:
                raise ValueError("Dry transfer found an unexpected number of native changes")
            terrain = trimesh.util.concatenate([mesh_from(r, out) for r in terrain_rows])
            packed = mesh_from(row, out)
            position_error = float(np.max(np.abs(packed.triangles - expected.triangles)))
            if position_error > .00002 or row.get("walkable") or row.get("collisionProxy"):
                raise ValueError("Reopened screen shape or collision state is invalid")
            contact = verify_contact(mesh_from(original[HOST], out),
                                     mesh_from(original[COLLISION_HOST], out), packed, terrain)

    archive = DETAIL / "photo-reference/366700c4abec0267.jpg"
    assets = {
        "archive_center_street_context": {
            "url": "https://www.berkeley.edu/wp-content/uploads/2020/07/BAMPFA.jpg",
            "path": str(archive), "sha256": sha256(archive.read_bytes()).hexdigest(),
        },
        "addison_screen_photo": {
            "page": "https://bampfa.org/program/outdoor-screen-lessons-semaphore",
            "url": "https://bamlive.s3.amazonaws.com/exhibition/On-the-Hour-Cauleen-Smith.jpg",
            "path": str(HERE / "addison-screen-reference.jpg"),
            "sha256": sha256((HERE / "addison-screen-reference.jpg").read_bytes()).hexdigest(),
        },
        "screen_width": "https://eastbayexpress.com/bampfa-is-back-2-1/",
        "screen_location": "https://bampfa.org/node/197072",
        "lidar": lidar,
    }
    return {
        "status": "verified_native_candidate",
        "scoped_features": [FEATURE, "w396383943.0"],
        "changed_features": [FEATURE],
        "base_path": str(BASE), "base_sha256": base_hash,
        "candidate_path": str(OUTPUT), "candidate_sha256": candidate_hash,
        "affected_node_names": [NODE], "affected_recipe_keys": list(RECIPES),
        "recipe_changes": {key: "removed generic ribbon behind the outdoor screen"
                           for key in RECIPES},
        "merge_spec": spec, "sources": assets,
        "geometry": {
            "photo_observation": "Dark display and thin black bezel set into a rounded brushed-steel surround.",
            "display_m": [WIDTH, HEIGHT], "display_bottom_native_m": BOTTOM,
            "station_from_packed_west_control_m": LEFT, "triangles": row["faces"],
            "materials": "Three vertex-color finishes, with no image maps or display content.",
        },
        "physical_contact": contact,
        "verification": {
            "unchanged_xml_spans_byte_identical": True,
            "complete_xml_reopened_with_expat": True,
            "native_payload_mesh_reopened": True,
            "maximum_packed_position_error_m": position_error,
            "bounds_and_scale_identical": True,
            "walkable_and_collision_meshes_preserved": True,
            "new_collision_chunks": 0,
            "merge_transfer_dry_validation": transfer,
        },
        "limitations": [
            "The published 30 ft display width controls scale. Display aspect ratio, mount elevation, station, and bezel depth are photo-informed estimates.",
            "LiDAR controls the nearby roof elevation. It does not resolve the display or casing.",
            "The facade detail is static. Validation used offline XML and geometry readback.",
        ],
    }


if __name__ == "__main__":
    pending = OUTPUT.with_suffix(".pending")
    if OUTPUT.exists() or pending.exists():
        raise FileExistsError("Expected a new native candidate")
    try:
        report = build(pending)
        pending.rename(OUTPUT)
        (HERE / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["physical_contact"], indent=2))
    finally:
        pending.unlink(missing_ok=True)
