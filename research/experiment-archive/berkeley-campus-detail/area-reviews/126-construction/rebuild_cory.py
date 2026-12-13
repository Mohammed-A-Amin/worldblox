"""Patch the photo-visible southeast cornice of Cory Hall into the v14 campus."""
import base64
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from merge_checked_native import (
    additions, apply_layout, field, folder_body, group_bytes, index_layout,
    layout, open_mapping, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node


HERE = Path(__file__).resolve().parent
DETAIL = HERE.parents[1]
BASE = once(DETAIL / "ground-photo-campus-v14-verified")
CANDIDATE = HERE / "Cory Hall Southeast Cornice.rbxlx"
NODE = "r00_c05_r18935_southeast_mitered_cornice"
HOST = "r00_c05_r18935_0_0_0_building"
RECIPE = "cornice-r18935-0-9-5"
SCALE = .28
PROJECTION = 1.15
OVERLAP = .26
SOUTH_RETURN = 7.0
FASCIA_HEIGHT = 1.50
CAP_HEIGHT = .075


def blob(block):
    return base64.b64decode("".join(
        item.findtext("Properties/string[@name='Value']")
        for item in children_by_name(ET.fromstring(block)).values()
    ), validate=True)


def triangles(row, payload):
    return (geometry_columns(row, payload)[0].astype(float) + row["center"]) * SCALE


def decoded_mesh(row, source, origin):
    xyz = triangles(row, blob(group_bytes(source, "Geometry", row["key"]))) + origin
    return trimesh.Trimesh(xyz.reshape(-1, 3), np.arange(xyz.size // 3).reshape(-1, 3),
                           process=False)


def wall_support(host, corner, inwards, normals, runs, bottom, top):
    report = {}
    for label, direction, normal, run in zip(("east", "south"), inwards, normals, runs):
        stations = np.linspace(.22, run - .15, 12)
        elevations = np.linspace(bottom + .10, top - .10, 4)
        starts = np.array([
            [*(corner + station * direction + 2 * normal), height]
            for station in stations for height in elevations
        ])[:, [0, 2, 1]]
        rays = np.tile([-normal[0], 0., -normal[1]], (len(starts), 1))
        hits, indices, _ = host.ray.intersects_location(starts, rays, multiple_hits=False)
        offsets = (hits[:, [0, 2]] - starts[indices][:, [0, 2]]) @ normal + 2
        if len(indices) != len(starts) or np.max(np.abs(offsets)) > .13:
            raise ValueError(f"{label} host registration failed: {len(indices)} hits, offsets {offsets}")
        report[label] = {
            "wall_hits": len(indices),
            "wall_normal_offset_m": [float(offsets.min()), float(offsets.max())],
            "minimum_inset_from_hit_plane_m": float(OVERLAP + offsets.min()),
        }
    return report


def solid(corner, inwards, normals, runs, outside, bottom, top, rgb):
    east, south = inwards
    east_normal, south_normal = normals
    outer_corner = np.linalg.solve(normals, [outside, outside])
    inner_corner = np.linalg.solve(normals, [-OVERLAP, -OVERLAP])
    east_end, south_end = east * runs[0], south * runs[1]
    points = corner + np.array([
        east_end - OVERLAP * east_normal, east_end + outside * east_normal,
        outer_corner, south_end + outside * south_normal,
        south_end - OVERLAP * south_normal, inner_corner,
    ])
    faces = np.array([[0, 1, 2], [0, 2, 5], [5, 2, 3], [5, 3, 4]])
    mesh = trimesh.creation.extrude_triangulation(points - corner, faces, top - bottom)
    mesh.vertices = mesh.vertices[:, [0, 2, 1]] + [corner[0], bottom, corner[1]]
    mesh.invert()
    if not mesh.is_volume:
        raise ValueError("Cornice solid has invalid winding or open faces")
    mesh.visual.vertex_colors = np.tile([*rgb, 255], (len(mesh.vertices), 1)).astype("u1")
    return mesh


def verify_bytes(source, output, edits):
    """Compare untouched spans and hash both files in the same traversal."""
    source_hash, output_hash = sha256(), sha256()
    src_at = out_at = 0
    for start, stop, replacement in sorted([*edits, (len(source), len(source), b"")]):
        for pos in range(src_at, start, 4 << 20):
            original = source[pos:min(start, pos + (4 << 20))]
            written = output[out_at:out_at + len(original)]
            if original != written:
                raise ValueError(f"Unexpected change outside authorized XML splices at {pos}")
            source_hash.update(original)
            output_hash.update(written)
            out_at += len(original)
        source_hash.update(source[start:stop])
        written = output[out_at:out_at + len(replacement)]
        if written != replacement:
            raise ValueError("Candidate contains an incomplete XML splice")
        output_hash.update(written)
        src_at = stop
        out_at += len(written)
    if out_at != len(output):
        raise ValueError("Unexpected candidate data after verified XML spans")
    return source_hash.hexdigest(), output_hash.hexdigest()


def build(pending):
    controls = json.loads((HERE.parent / "38/native-controls.json").read_text())
    origin = np.array(controls["metric_frame_origin_m"])
    east, south = (controls["wall_edges"][f"r18935-e000{i}"] for i in (8, 9))
    corner = np.array(south["start"])
    inwards = np.array([-np.array(east["axis"]), south["axis"]])
    normals = np.array([east["outward"], south["outward"]])
    runs = (east["length_m"] / 6, SOUTH_RETURN)
    ledger_review = json.loads((HERE.parent / "38/review.json").read_text())
    top = ledger_review["measurement_controls"]["packed_edge_eave_elevation_m"]

    with open_mapping(BASE) as source:
        start, stop, before = field(source, "manifest")
        if before["metersPerStud"] != SCALE:
            raise ValueError("Expected native 0.28 m/stud")
        rows = {row["node"]: row for row in before["meshes"] if "r18935" in row["node"]}
        host = decoded_mesh(rows[HOST + "-wall-finish"], source, origin)
        roof = decoded_mesh(rows[HOST + "-roof-finish"], source, origin)
        bottom = top - FASCIA_HEIGHT
        contact = wall_support(host, corner, inwards, normals, runs, bottom, top)
        roof_starts = np.vstack([
            corner + np.linspace(.35, run - .2, 12)[:, None] * direction - .15 * normal
            for run, direction, normal in zip(runs, inwards, normals)
        ])
        down = np.tile([0., -1., 0.], (len(roof_starts), 1))
        starts = np.c_[roof_starts[:, 0], np.full(len(down), top + 8), roof_starts[:, 1]]
        hits, indices, _ = roof.ray.intersects_location(starts, down, multiple_hits=False)
        roof_delta = hits[:, 1] - top
        if len(indices) != len(starts) or max(abs(roof_delta)) > CAP_HEIGHT:
            raise ValueError(f"Cornice coping missed the packed eave: {len(indices)}, {roof_delta}")
        contact["roof"] = {
            "hits": len(indices), "sample_inset_m": .15,
            "roof_minus_eave_m": [float(roof_delta.min()), float(roof_delta.max())],
        }

        fascia = solid(corner, inwards, normals, runs, PROJECTION, bottom, top, (162, 155, 139))
        coping = solid(corner, inwards, normals, runs, PROJECTION + .045, top - .02,
                       top + CAP_HEIGHT, (115, 124, 105))
        mesh = trimesh.util.concatenate([fascia, coping])
        mesh.vertices -= origin
        manifest = deepcopy(before)
        arrays, images = ET.Element("Geometry"), ET.Element("Images")
        bounds = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors},
                           np.zeros(3), SCALE, arrays, images, manifest, NODE, None)
        if len(bounds) != 1 or np.any(bounds[0][0] < before["bounds"][0]) or np.any(
            bounds[0][1] > before["bounds"][1]
        ):
            raise ValueError("Cornice changed campus bounds or exceeded the single-mesh budget")
        row = manifest["meshes"][-1]
        row["walkable"] = False
        if any(other["key"] == row["key"] for other in before["meshes"]):
            raise ValueError("Packed key collision")
        manifest["triangles"] += row["faces"]
        insertion = folder_body(source, "Geometry")
        patch = ET.tostring(arrays[0], encoding="utf-8")
        placements = index_layout(layout(source))
        existing = placements[RECIPE]
        if existing[1]["kit"] != "SillBand" or existing[1]["feature"] != "r18935":
            raise ValueError("Expected the generic SillBand at the rebuilt east eave span")
        edits = apply_layout(source, {RECIPE: (existing, None)})
        edits += [(start, stop, serialized(manifest)), (insertion, insertion, patch)]
        write_with_edits(source, pending, edits)

        with open_mapping(pending) as output:
            base_hash, candidate_hash = verify_bytes(source, output, edits)
            result = field(output, "manifest")[2]
            spec = {
                "key": "cory-southeast-cornice", "baseline": str(BASE),
                "patch": str(CANDIDATE), "patch_sha256": candidate_hash,
                "nodes": "^" + NODE + "$", "placements": "^" + RECIPE + "$",
            }
            if result != manifest or row.get("walkable") or row.get("collisionProxy"):
                raise ValueError("Candidate manifest or collision flags did not round-trip")
            change = scoped_ids(placements, output, spec["placements"])
            _, incoming, new_images, audit = additions(
                deepcopy(before), before, result, source, source, output, spec,
            )
            if change != {RECIPE: (existing, None)} or len(audit) != 1 or len(incoming) != 1 or new_images:
                raise ValueError("Unexpected native transfer scope")
            unpacked = blob(group_bytes(output, "Geometry", row["key"]))
            error = float(np.max(abs(triangles(row, unpacked) - mesh.triangles)))
            if error > .00002:
                raise ValueError(f"Packed cornice moved by {error} m")

    ledger = ledger_review["evidence_ledger"]
    lidar = [
        Path(".cache/return-roofs-campus") / f"r18935-{period}.npy"
        for period in ("primary", "reference")
    ]
    return {
        "status": "verified_native_candidate",
        "feature": "r18935",
        "base_path": str(BASE), "base_sha256": base_hash,
        "candidate_path": str(CANDIDATE), "candidate_sha256": candidate_hash,
        "merge_spec": spec,
        "affected_node_names": [NODE], "affected_recipe_keys": [RECIPE],
        "native_mesh_key": row["key"], "triangles": row["faces"],
        "sources": {
            "photographs": ledger[:2],
            "photo_ledger": "../38/review.json",
            "native_controls": "../38/native-controls.json",
            "roof_survey_gate": "../../ground-photo-campus-v14-verified/seven-surveyed-roofs.json",
            "archive_roof_samples": [
                {"path_relative_to_repo": str(p), "sha256": sha256(p.read_bytes()).hexdigest()}
                for p in lidar
            ],
            "accessibility": "https://dac.berkeley.edu/wayfinding/campus-buildings/cory-hall",
            "wall_holdout": "../../refined/native-wall-holdout.json",
        },
        "observations": {
            "photo": "Continuous square-mitered concrete fascia and deep flat soffit above recessed ribbon glazing, with a thin muted coping on top. The patch ends after the southeast corner bay.",
            "pixel_picks_commons": {"top_outer_corner": [467, 60], "soffit_outer_corner": [467, 145],
                                    "soffit_inner_corner": [471, 198], "ribbon_belt_corner": [471, 242]},
            "edges": [east["id"], south["id"]],
            "corner_east_south_m": corner.tolist(), "eave_elevation_m": top,
            "estimated_dimensions_m": {"fascia_height": FASCIA_HEIGHT, "soffit_projection": PROJECTION,
                                       "coping_height_above_eave": CAP_HEIGHT, "south_return": SOUTH_RETURN},
            "east_run_m": runs[0],
        },
        "physical_contact": contact,
        "verification": {
            "unchanged_xml_spans_byte_identical": True, "geometry_chunks_added": 1,
            "removed_procedural_placements": 1, "added_collision_chunks": 0,
            "closed_oriented_solids": 2, "maximum_packed_position_error_m": error,
            "merge_transfer_dry_validation": audit,
        },
        "limitations": [
            "Coping and fascia dimensions are photo-informed modeling estimates. Archive roof samples were used as a check on the stock roof elevation, and do not resolve cornice projection or section height.",
            "No metric entry control was available for the southwest or northwest doors. The ribbon recess, lower windows, projecting fins and the cornice beyond this corner were held.",
            "Validation is offline against the native payload. Roblox Studio was not opened.",
        ],
    }


if __name__ == "__main__":
    pending = CANDIDATE.with_suffix(".pending")
    if CANDIDATE.exists() or pending.exists():
        raise FileExistsError("Expected a new candidate output")
    try:
        report = build(pending)
        pending.rename(CANDIDATE)
        (HERE / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        pending.unlink(missing_ok=True)
