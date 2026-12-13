"""Produce and verify the Davis west projection proof from the repository root."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import trimesh

from benchmark_native import geometry_columns, load_place, once

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
EDGE_ID = "w24024351-e0003"
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
WALL = "mesh_01314"
BAND = "mesh_01315"


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        result = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def score(offset):
    return dict(count=len(offset), mae_m=float(np.abs(offset).mean()),
                p90_m=float(np.quantile(np.abs(offset), .9)))


def run():
    place = once(ROOT / "ground-photo-campus-v2")
    manifest, placements, blobs, _, _ = load_place(place)
    rows = {row["key"]: row for row in manifest["meshes"]}
    scale = manifest["metersPerStud"]
    edge = read("build/wall-observability/edges.json")["features"][EDGE_ID]
    trial_path = Path("build/davis-survey-outline/grade.json")
    trial = read(trial_path)
    projection, = trial["projections"]
    low_s, low_h, high_s, high_h = projection["bounds"]
    front = projection["depth_m"]
    back = 2.88

    surveys = [Path(f"build/facade-strips/davis-{i}-0.npz") for i in range(2)]
    with np.load(surveys[0]) as strip:
        a, axis, outward = [strip[name] for name in ("a", "d", "v")]
    edge_start = np.array(edge["start"])
    assert np.allclose(outward, edge["outward"])
    assert np.allclose(axis, -np.asarray(edge["axis"]))
    edge_zero = float((edge_start - a) @ axis)
    assert np.allclose(edge_start, a + edge_zero * axis + 3 * outward)
    assert abs(edge_zero - edge["length_m"]) < .10

    def section(vertices):
        xy = vertices[..., [0, 2]] - a
        return np.stack((xy @ axis, xy @ outward, vertices[..., 1]), axis=-1)

    def assemble(coords):
        s, depth, height = np.asarray(coords).T
        xy = a + s[:, None] * axis + depth[:, None] * outward
        return np.column_stack((xy[:, 0], height, xy[:, 1])) - ORIGIN

    def native(key):
        row = rows[key]
        xyz, *_ = geometry_columns(row, blobs[key])
        return section((xyz + row["center"]) * scale + ORIGIN)

    wall = native(WALL)
    west = wall[(np.abs(wall[:, :, 1] - 3) < .2).all(axis=1)]
    assert west.shape == (384, 3, 3)
    # The OSM edge is straight, while the native triangles have a small offset.
    # Fit that exact host line only over the affected height and station range.
    relevant = west[(west[:, :, 0].max(axis=1) >= low_s)
                    & (west[:, :, 0].min(axis=1) <= high_s)
                    & (west[:, :, 2].max(axis=1) >= low_h)
                    & (west[:, :, 2].min(axis=1) <= high_h)]
    wall_s, wall_d, _ = relevant.reshape(-1, 3).T
    host_line = np.polyfit(wall_s, wall_d, 1)
    residual = float(np.max(np.abs(np.polyval(host_line, wall_s) - wall_d)))
    assert residual < .04
    wall_depths = np.polyval(host_line, [low_s, high_s])
    assert back < min(wall_depths) - residual < max(wall_depths) + residual < front
    band = native(BAND)
    west_band = band[(band[:, :, 1] > 2.6).all(axis=1)]
    assert len(west_band) == 12 and west_band[:, :, 2].min() > high_h

    # Closed proof volume with the rear face buried in the existing shell.
    vertices = [(s, d, h) for s in (low_s, high_s) for d in (back, front)
                for h in (low_h, high_h)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [(i, j, k) for i, j, k, l in quads] + [(i, k, l) for i, j, k, l in quads]
    model = trimesh.Trimesh(vertices=assemble(vertices), faces=faces, process=False)
    if model.volume < 0:
        model.invert()
    model.visual.face_colors = [173, 168, 155, 255]
    mesh_path = OUT / "west-projection.glb"
    model.export(mesh_path)
    reloaded = trimesh.load(mesh_path, force="mesh", process=False)
    assert reloaded.is_watertight and reloaded.is_winding_consistent
    live = section(reloaded.vertices + ORIGIN)
    np.testing.assert_allclose(live, vertices, atol=2e-5, rtol=0)
    front_live = float(live[live[:, 1] > 3, 1].mean())

    flights = {}
    for path, dataset in zip(surveys, ["CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"]):
        with np.load(path) as survey:
            s, d, h, strip_ids = [survey[key] for key in ("st", "side", "z", "src")]
        inside = (s > low_s) & (s < high_s) & (h > low_h) & (h < high_h)
        before = score(d[inside] - np.polyval(host_line, s[inside]))
        after = score(d[inside] - front_live)
        assert after["mae_m"] < before["mae_m"] and after["p90_m"] < before["p90_m"]
        flights[dataset] = {
            "source": str(path), "sha256": digest(path), "all_returns_in_rectangle": True,
            "before_native_wall_plane": before, "after_reloaded_projection": after,
            "within_0_20_m_by_strip": {
                str(int(i)): int(n) for i, n in zip(*np.unique(
                    strip_ids[inside & (abs(d - front_live) <= .2)], return_counts=True))
            },
        }

    suppressed = []
    for row in placements["modules"]:
        if row.get("wall") != "w24024351-0-3" or row.get("kit") != "Inset-StudioBay":
            continue
        s, d, h = section(np.asarray(row["xyz"]) + ORIGIN)
        if low_s < s < high_s and low_h < h < high_h:
            suppressed.append(row["id"])
    assert len(suppressed) == 4

    return {
        "host": {"place": str(place), "place_sha256": digest(place), "tile": "r00_c05",
                 "wall_finish": rows[WALL], "wall_blob_sha256": sha256(blobs[WALL]).hexdigest(),
                 "west_band": rows[BAND], "collision": rows["mesh_00069"],
                 "west_finish_triangles_in_projection_neighborhood": len(relevant),
                 "wall_line_depth_fit": host_line.tolist(), "wall_line_max_residual_m": residual,
                 "west_band_min_elevation_m": float(west_band[:, :, 2].min())},
        "transform": {
            "edge": edge, "survey_a_east_south_m": a.tolist(),
            "survey_axis_north_corner_toward_south_corner": axis.tolist(),
            "survey_outward": outward.tolist(), "depth_at_osm_m": 3.,
            "edge_station_from_survey": f"{edge_zero} - survey_station",
            "assembled_origin_east_up_south_m": ORIGIN.tolist(), "meters_per_stud": scale,
            "formula": "east/south = survey_a + survey_axis * station + survey_outward * depth; use absolute elevation as up, then subtract assembled origin; divide by meters_per_stud for Roblox coordinates",
        },
        "projection": {"source_trial": str(trial_path), "survey_component": projection,
                       "footprint_in_section_coordinates": vertices, "length_m": high_s - low_s,
                       "height_m": high_h - low_h, "depth_outside_osm_m": front - 3,
                       "depth_outside_native_wall_m": (front - wall_depths[::-1]).tolist(),
                       "rear_depth_m": back, "proof_mesh": mesh_path.name,
                       "mesh_sha256": digest(mesh_path), "closed_triangles": len(reloaded.faces),
                       "volume_m3": reloaded.volume, "suppressed_modules": suppressed,
                       "suppression_basis": "Trial removal for four generic ribbon modules centered on the photo's opaque central rib area. Merge reviewer should inspect kit extents and overlaps at both ends."},
        "flight_verification": flights,
        "unintegrated_flanking_survey_plane_bounds": trial["planes"],
    }


if __name__ == "__main__":
    result = run()
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["flight_verification"], indent=2))
