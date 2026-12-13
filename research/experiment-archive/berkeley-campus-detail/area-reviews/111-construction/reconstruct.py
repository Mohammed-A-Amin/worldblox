"""Pack the photo-identified, LiDAR-registered south entrance canopy."""
import base64
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns
from merge_checked_native import field, folder_body, group_bytes, once, open_mapping, serialized, write_with_edits
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
CAMPUS = OUT.parents[1]
BASE = CAMPUS / "ground-photo-campus-v14-verified"
REPO = CAMPUS.parents[1]
TARGET = "w24024683"
NODE = "r01_c00_w24024683_south-entrance-canopy"
CANDIDATE = OUT / "Barker Hall - South Entrance Canopy.rbxlx"
WOOD = (77, 61, 53, 255)
EDGE = (94, 76, 66, 255)
CONCRETE = (168, 162, 147, 255)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_geometry(source, row):
    raw = group_bytes(source, "Geometry", row["key"])
    chunks = re.findall(rb'<string name="Value">([^<]+)</string>', raw)
    return geometry_columns(row, base64.b64decode(b"".join(chunks), validate=True))[0]


def intersections(triangles, point):
    """Cast along the axis omitted from the 2D point, returning all third coordinates."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v, o = b - a, c - a, point - a[:, :2]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (o[:, 0] * v[:, 1] - o[:, 1] * v[:, 0]) / det
        t = (u[:, 0] * o[:, 1] - u[:, 1] * o[:, 0]) / det
    inside = (abs(det) > 1e-9) & (s >= -1e-7) & (t >= -1e-7) & (s + t <= 1 + 1e-7)
    return (a[:, 2] + s * u[:, 2] + t * v[:, 2])[inside]


def box(stations, heights, depths, color):
    limits = np.array([stations, heights, depths])
    mesh = trimesh.creation.box(extents=np.diff(limits).ravel())
    mesh.apply_translation(limits.mean(axis=1))
    mesh.visual.vertex_colors = color
    return mesh


def checked_replay(source, candidate, edits):
    """Compare all retained bytes as well as the literal inserted payloads."""
    before = after = 0
    for begin, end, payload in sorted(edits) + [(len(source), len(source), b"")]:
        size = begin - before
        for offset in range(0, size, 4 << 20):
            count = min(4 << 20, size - offset)
            assert source[before+offset:before+offset+count] == candidate[after+offset:after+offset+count]
        after += size
        assert candidate[after:after+len(payload)] == payload
        after += len(payload)
        before = end
    assert after == len(candidate)


def main():
    input_place = once(BASE)
    base_sha = digest(input_place)
    origin = np.array(json.loads((BASE / "Rebuilt/geometry/manifest.json").read_text())[
        "assembled_origin_east_up_south_m"])
    surveys = [REPO / f"build/facade-strips/barker-{flight}-2.npz" for flight in (0, 1)]
    with np.load(surveys[0]) as archive:
        along, outward = archive["d"], archive["v"]
        wall_start = archive["a"] + 3 * outward

    survey_checks = {}
    for path in surveys:
        with np.load(path) as archive:
            assert np.allclose(archive["a"] + 3 * archive["v"], wall_start)
            depth = archive["side"] - 3
            mask = (depth >= 1.2) & (archive["st"] >= 3) & (archive["z"] >= 76.55) & (archive["z"] <= 76.95)
            for strip in np.unique(archive["src"][mask]):
                take = mask & (archive["src"] == strip)
                survey_checks[str(int(strip))] = {
                    "returns": int(take.sum()),
                    "median_elevation_m": round(float(np.median(archive["z"][take])), 3),
                    "station_range_m": [round(float(f(archive["st"][take])), 3) for f in (min, max)],
                    "max_observed_projection_m": round(float(max(depth[take])), 3),
                }
    assert set(survey_checks) == {"603", "611", "3731"}

    span, offset, top = (3.0, 39.55), 2.99, 76.73
    with open_mapping(input_place) as source:
        m0, m1, manifest = field(source, "manifest")
        scale = manifest["metersPerStud"]
        assert scale == 0.28
        assert not any(row["node"] == NODE for row in manifest["meshes"])

        def world_faces(row):
            return (read_geometry(source, row) + row["center"]) * scale + origin

        wall, = [row for row in manifest["meshes"] if TARGET in row["node"] and row["node"].endswith("-wall-finish")]
        proxy, = [row for row in manifest["meshes"] if TARGET in row["node"] and row.get("collisionProxy")]

        def wall_coordinates(row):
            faces = world_faces(row)
            delta = faces[..., [0, 2]] - wall_start
            return np.stack((delta @ along, faces[..., 1], delta @ outward), axis=-1)

        stations = np.arange(3.25, 39.5, 0.5)
        structural = wall_coordinates(proxy)
        finish = wall_coordinates(wall)
        contacts = [intersections(structural, [s, top - 0.09]) for s in stations]
        assert all(np.any(abs(hits) < 0.065) for hits in contacts)
        finish_contacts = sum(bool(np.any(abs(intersections(finish, [s, top - 0.09])) < 0.065))
                              for s in stations)
        assert finish_contacts >= 10

        walking = [
            world_faces(row)[..., [0, 2, 1]] for row in manifest["meshes"]
            if row["walkable"] and row["node"].startswith(("r01_c00_", "r01_c01_"))
        ]
        grades = np.concatenate(walking)

        def ground(station, depth):
            point = wall_start + station * along + depth * outward
            heights = intersections(grades, point)
            assert len(heights) and 66 < max(heights) < 74
            return float(max(heights))

        solids = [
            box(span, (top - 0.20, top), (-0.085, offset), EDGE),
            box((span[0]+0.07, span[1]-0.07), (top - 0.43, top - 0.15), (2.27, 2.52), WOOD),
        ]
        for station in np.arange(3.55, 39.55, 1.12):
            solids.append(box((station - 0.05, station + 0.05), (top - 0.33, top - 0.16),
                              (-0.075, 2.87), WOOD))

        supports = []
        radius, bearing_depth = 0.235, 2.40
        for station in (5.15, 10.4, 15.65, 20.9, 26.15, 31.4, 36.65):
            samples = [ground(station, bearing_depth)]
            for angle in np.arange(16) * 2 * np.pi / 16:
                samples.append(ground(station + radius * np.cos(angle), bearing_depth + radius * np.sin(angle)))
            foot, head = min(samples) - 0.10, top - 0.39
            column = trimesh.creation.cylinder(radius=radius, height=head-foot, sections=20)
            column.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, [1, 0, 0]))
            column.apply_translation([station, (foot+head)/2, bearing_depth])
            column.visual.vertex_colors = CONCRETE
            solids.append(column)
            supports.append({"station_m": station, "ground_range_m": [min(samples), max(samples)],
                             "base_elevation_m": foot, "top_elevation_m": head,
                             "beam_overlap_m": 0.04})

        clearances = [top - 0.43 - ground(s, d) for s in np.arange(3.05, 39.55, 0.5)
                      for d in (0.2, 1.5, 2.4, 2.95)]
        assert min(clearances) > 2.5
        mesh = trimesh.util.concatenate(solids)
        transform = np.eye(4)
        transform[[0, 2], 0] = along
        transform[[0, 2], 2] = outward
        transform[:3, 3] = [wall_start[0], 0, wall_start[1]]
        assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0

        arrays, images = ET.Element("geometry"), ET.Element("images")
        packed = {"meshes": [{}] * len(manifest["meshes"])}
        lower, upper = np.array(manifest["bounds"])
        for lo, hi in pack_node(transform, mesh, {"vertex_colors": mesh.visual.vertex_colors}, -origin,
                                scale, arrays, images, packed, NODE, None):
            assert np.all(lower <= lo) and np.all(hi <= upper)
        row, = packed["meshes"][len(manifest["meshes"]):]
        assert len(images) == 0
        row["walkable"] = False
        key = row["key"]
        assert key not in {item["key"] for item in manifest["meshes"]}
        updated = {**manifest, "meshes": [*manifest["meshes"], row],
                   "triangles": manifest["triangles"] + row["faces"]}
        insertion = folder_body(source, "Geometry")
        edits = [(m0, m1, serialized(updated)), (insertion, insertion, ET.tostring(arrays[0]))]

        assert not CANDIDATE.exists()
        try:
            write_with_edits(source, CANDIDATE, edits)
            with open_mapping(CANDIDATE) as candidate:
                checked_replay(source, candidate, edits)
                assert field(candidate, "manifest")[2] == updated
                actual = (read_geometry(candidate, row) + row["center"]) * scale + origin
                expected = trimesh.transform_points(mesh.vertices, transform)[mesh.faces]
                assert np.allclose(actual, expected, atol=1e-5, rtol=0)
                assert row["faces"] == len(mesh.faces)
        except BaseException:
            CANDIDATE.unlink(missing_ok=True)
            raise

    photo_names = ["cd4cfc4234cd7032c3.jpg", "b963ccb9f6ab94c787.jpg"]
    photos = json.loads((CAMPUS / "accessibility-photos/receipt.json").read_text())
    photo_receipts = next(rows for rows in photos.values() if isinstance(rows, list)
                          and any(isinstance(item, dict) and item.get("file") == photo_names[0] for item in rows))
    references = [{"path": str(CAMPUS / "accessibility-photos" / item["file"]), "url": item["url"],
                   "sha256": digest(CAMPUS / "accessibility-photos" / item["file"])}
                  for item in photo_receipts if item.get("file") in photo_names]
    receipt = {
        "status": "validated", "feature_id": TARGET, "base_path": str(input_place),
        "base_sha256": base_sha, "candidate_path": str(CANDIDATE), "candidate_sha256": digest(CANDIDATE),
        "affected_nodes": [NODE], "geometry_recipe_keys": [key], "procedural_recipe_keys_changed": [],
        "native_changes": [{"node": NODE, "key": key, "chunk": row["chunk"], "faces_after": row["faces"]}],
        "source_references": [*references, *({"path": str(path), "sha256": digest(path)} for path in surveys)],
        "observations": {
            "photo": "UC Berkeley identifies this as the south entrance. Overview shows a thin dark fascia, exposed members and round concrete supports set behind the fascia. The close-up shows glazed double doors at the back of the covered frontage.",
            "survey": survey_checks, "wall_station_zero_east_south_m": wall_start.tolist(),
            "canopy_stations_m": span, "top_elevation_m": top, "projection_m": offset,
        },
        "physical_contact": {
            "native_wall_key": wall["key"], "structural_proxy_key": proxy["key"],
            "structural_wall_plane_contacts": len(contacts), "visible_wall_plane_contacts": finish_contacts,
            "roof_wall_overlap_m": 0.085, "support_diameter_m": radius * 2,
            "supports": supports, "minimum_sampled_overhead_clearance_m": min(clearances),
        },
        "verification": {
            "command": "Run reconstruct.py from the worldblox root with the requested interpreter and PYTHONPATH, OPENBLAS_NUM_THREADS=1 and PYTHONDONTWRITEBYTECODE=1.",
            "results": "Packed geometry decoded to the authored face coordinates within 0.01 mm. The source and candidate share identical bytes outside the two recorded splice ranges. All existing geometry, procedural placements, images, runtime scripts, collision and terrain retain their original bytes. The new visual mesh uses walkable=false. No Studio test.",
        },
        "held_details": [
            "Doorway station, threshold and absolute structural recess depth were not independently registered. Existing shell and door treatment are retained.",
            "The survey crop ends 3 m out from the native wall. The chosen 2.99 m projection reaches the survey boundary, so the actual leading edge and eastern continuation may extend farther.",
            "Column station and diameter, beam layout, thicknesses and palette are visual estimates. Columns are visual only to avoid changing walking routes.",
        ],
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
