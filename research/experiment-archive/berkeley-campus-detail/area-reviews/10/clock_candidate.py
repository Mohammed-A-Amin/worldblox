"""Build and measure a clock-only replacement for the detailed Campanile."""
import json
from pathlib import Path

import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
import trimesh

from inspect_area import DETAIL, OSM, OUT, digest, load_mesh, native_blobs, read
from research.berkeley.landmark_details import BRONZE, Relief, campanile
from worldblox.grid import Grid

FEATURE = "w1013163515"
DIAMETER = 17 * .3048
CENTER_Y = 157.9
MARK_HEIGHT = .30
CLOCK_SOURCE = "https://visit.berkeley.edu/campus-attractions/campanile-sather-tower/history-campanile/clocks"
PHOTO = "https://opt-cdn.berkeley.edu/app/uploads/2021/05/2021-Commencement-Program.pdf#page=3"
GLYPHS = {
    "I": [[(0, -.15), (0, .15)]],
    "V": [[(-.068, .15), (0, -.15), (.068, .15)]],
    "X": [[(-.068, -.15), (.068, .15)], [(-.068, .15), (.068, -.15)]],
}


def roman_mark(numeral):
    strokes = []
    for glyph, shift in zip(numeral, (np.arange(len(numeral)) - (len(numeral)-1)/2) * .175):
        for line in GLYPHS[glyph]:
            strokes.append(LineString([(x + shift, y) for x, y in line]).buffer(.021, cap_style=2))
    return unary_union(strokes).intersection(box(-1, -MARK_HEIGHT/2, 1, MARK_HEIGHT/2))


def main():
    audit = read(OUT / "native-readback.json")
    osm = read(OSM)["elements"]
    ring = next(e["nodes"] for e in osm if e["type"] == "way" and e["id"] == int(FEATURE[1:]))
    nodes = {e["id"]: e for e in osm if e["type"] == "node" and e["id"] in ring}
    grid = Grid()
    footprint = Polygon([grid.project(nodes[i]["lon"], nodes[i]["lat"]) for i in ring])
    center = np.array(footprint.centroid.coords[0])
    rectangle = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)
    tangent = max(np.diff(rectangle, axis=0), key=lambda v: abs(v[0]))
    tangent = tangent / np.linalg.norm(tangent)
    if tangent[0] < 0:
        tangent *= -1
    normal = np.array([-tangent[1], tangent[0]])
    frames = ((tangent, normal), (-tangent, -normal), (normal, -tangent), (-normal, tangent))

    # Preserve the source landmark's original hands. Their modeled proportions
    # and static time are outside this change.
    landmark = campanile(footprint)
    existing = landmark["clock"]
    assert len(existing) == 56
    assembled_origin = np.asarray(audit["assembly_origin_east_up_south_m"])
    candidate_dir = DETAIL / "complete"
    candidate_manifest = read(candidate_dir / "Rebuilt/geometry/manifest.json")
    np.testing.assert_allclose(candidate_manifest["assembled_origin_east_up_south_m"], assembled_origin)
    conversion = candidate_dir / "Roblox Studio/Campus/conversion.json"
    place = next(conversion.parent.glob("*.rbxlx"))
    target = "r02_c05_w1013163515_landmark_clock"
    granite = "r02_c05_w1013163515_landmark_granite"
    entries = {m["node"]: m for m in read(conversion)["meshes"] if m["node"] in {target, granite}}
    blobs = native_blobs({m["key"] for m in entries.values()}, place)
    native = {name: load_mesh(entry, blobs[entry["key"]], assembled_origin, candidate_manifest["meters_per_stud"])
              for name, entry in entries.items()}

    def check_vertex_readback(generated, exported):
        from scipy.spatial import cKDTree
        delta, _ = cKDTree(exported.vertices).query(generated.vertices)
        assert delta.max() < 1e-5
        return float(delta.max())

    clock_error = check_vertex_readback(trimesh.util.concatenate(existing), native[target])
    shaft_error = check_vertex_readback(trimesh.util.concatenate(landmark["granite"]), native[granite])
    marks = []
    metrics = []
    for face_index, (axis, outward) in enumerate(frames):
        groups = {"numerals": []}
        surface = Relief([center[0], 0, center[1]], axis, outward, groups)
        for hour, numeral in enumerate(("XII","I","II","III","IIII","V","VI","VII","VIII","IX","X","XI")):
            theta = hour * np.pi / 6
            radius = (DIAMETER - MARK_HEIGHT) / 2
            profile = translate(roman_mark(numeral), radius * np.sin(theta), CENTER_Y + radius * np.cos(theta))
            surface.solid("numerals", profile, 3.60, .080, BRONZE)
        current = trimesh.util.concatenate(existing[face_index*14:face_index*14+12])
        candidate = trimesh.util.concatenate(groups["numerals"])
        v = candidate.vertices
        wall_half_width = (7.55 + (7.22 - 7.55) * (v[:, 1] - 105.1) / (161.45 - 105.1)) / 2
        wall_distance = (v[:, [0, 2]] - center) @ outward - wall_half_width
        assert wall_distance.min() < -.01 and wall_distance.max() > .04
        assert np.max(abs((v[:, [0, 2]] - center) @ axis)) < wall_half_width.min() - .9
        metrics.append({"outward_east_south": outward.tolist(),
                        "detailed_old_vertical_numeral_span_m": float(np.ptp(current.vertices[:, 1])),
                        "candidate_vertical_numeral_span_m": float(np.ptp(v[:, 1])),
                        "numeral_depth_from_shaft_surface_min_max_m": [float(wall_distance.min()),
                                                                       float(wall_distance.max())]})
        marks.extend(groups["numerals"])
        marks.extend(existing[face_index*14+12:face_index*14+14])

    model = trimesh.util.concatenate(marks)
    assert model.is_volume
    output = OUT / "campanile-clock.glb"
    model.apply_translation(-np.asarray(audit["assembly_origin_east_up_south_m"]))
    model.export(output)
    reloaded = trimesh.load_mesh(output, process=False)
    np.testing.assert_allclose(reloaded.bounds, model.bounds, atol=1e-5, rtol=0)
    measured = float(np.ptp(reloaded.vertices[:, 1]))
    assert abs(measured - DIAMETER) < .003
    metadata = {
        "feature_id": FEATURE, "physical_building": "Sather Tower",
        "tile_id": "r02_c05", "target_node": target,
        "integrated_candidate_readback": {
            "clock_mesh_key": entries[target]["key"], "shaft_mesh_key": entries[granite]["key"],
            "clock_native_blob_sha256": __import__("hashlib").sha256(blobs[entries[target]["key"]]).hexdigest(),
            "shaft_native_blob_sha256": __import__("hashlib").sha256(blobs[entries[granite]["key"]]).hexdigest(),
            "clock_and_shaft_max_vertex_errors_m": [clock_error, shaft_error],
        },
        "scope": "Replacement detailed-landmark clock mesh. Four sets of Roman numeral relief with original hands.",
        "source_links": [CLOCK_SOURCE, PHOTO],
        "source_sha256": {
            str(OSM): digest(OSM),
            "research/berkeley/landmark_details.py": digest(Path("research/berkeley/landmark_details.py")),
            "research/berkeley/campanile-views/fit.json": digest(Path("research/berkeley/campanile-views/fit.json")),
            CLOCK_SOURCE: "93ef34ccb26a0da2b3ed1c185f32158d664d68c24c1a73594a9968ffacdb9de5",
        },
        "reference_diameter_m": DIAMETER, "glb_vertical_span_m": measured,
        "asset_sha256": digest(output),
        "coordinates": "Assembly-local metres, east/up/south.",
        "transform_to_parent_assembly": np.eye(4).tolist(),
        "transform_translation_to_absolute_east_up_south_m": audit["assembly_origin_east_up_south_m"],
        "triangle_count": len(reloaded.faces),
        "face_metrics": metrics, "baseline_native_clock": audit["clock"],
        "limitations": ["Roman numeral outlines are simplified geometric strokes. The source diameter is used as the vertical numeral extent.",
                        "Original detailed-landmark hand mesh and static displayed time are retained.",
                        "GLB material carries sRGB vertex colors. The native exporter uses its existing linear color conversion.",
                        "Use only if the parent candidate resolves the target node and the same assembly origin."],
    }
    (OUT / "campanile-clock.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Reopened {len(reloaded.faces)} clock triangles. Vertical span {measured:.6f} m on a {DIAMETER:.6f} m target.")


if __name__ == "__main__":
    main()
