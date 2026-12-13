"""Read back the V21 bridge guides and check the supplied map feature."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from shapely import Point
from shapely.geometry import LineString
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import field, group_bytes, open_mapping
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
CAMPUS = OUT.parents[1]
V21 = CAMPUS / "ground-photo-campus-v21-verified"
BASE = V21 / "Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
BASE_HASH = "4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b"


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def map_line(path, grid):
    entries = read(path)["elements"]
    nodes = {row["id"]: grid.project(row["lon"], row["lat"])
             for row in entries if row["type"] == "node"}
    way, = (row for row in entries if row["type"] == "way")
    return LineString([nodes[key] for key in way["nodes"]]), way["tags"]


def read_rail_rows(origin, scale, runs, grid):
    with open_mapping(BASE) as source:
        manifest = field(source, "manifest")[2]
        assert manifest["metersPerStud"] == scale
        report = []
        for run in runs:
            top = np.asarray(run["top_xyz"])
            line = LineString(top[:, [0, 2]])
            tube = trimesh.creation.cylinder(
                radius=run["radius_m"], segment=top, sections=8)
            reference = tube.triangles_center[np.ptp(tube.triangles[:, :, 2], axis=1) > 1]
            assert len(reference) == 16
            tiles = {tile.key for tile in grid.tiles() if tile.polygon.intersects(line.buffer(.2))}
            candidates = []
            for row in manifest["meshes"]:
                name = row["node"]
                if name[:7] not in tiles or "_metal_" not in name:
                    continue
                data = group_bytes(source, "Geometry", row["key"])
                blobs = virtual_blobs(ET.fromstring(b"<root>" + data + b"</root>"))
                positions = geometry_columns(row, blobs[row["key"]])[0]
                triangles = (positions + row["center"]) * scale + origin
                low, high = np.sort(top[:, [0, 2]], axis=0)
                xz = triangles[:, :, [0, 2]]
                keep = ((xz.min(axis=1) <= high + .2) &
                        (xz.max(axis=1) >= low - .2)).all(axis=1)
                if not keep.any():
                    continue
                vertex = triangles[keep].reshape(-1, 3)
                body = trimesh.Trimesh(vertex, np.arange(len(vertex)).reshape(-1, 3), process=False)
                _, distances, _ = trimesh.proximity.closest_point_naive(body, reference)
                candidates.append((row, distances, sha256(data).hexdigest()))
            best = np.min([entry[1] for entry in candidates], axis=0)
            assert max(best) < .001, best
            matched = [{"node": row["node"], "key": row["key"], "group_sha256": checksum,
                        "walkable": row["walkable"]}
                       for row, distances, checksum in candidates if min(distances) < .001]
            report.append({"side": run["side"], "north_to_south_stations_m": run["station_m"],
                           "top_endpoints_east_up_south_m": top.tolist(),
                           "construction_returns": run["construction_returns"],
                           "radius_m": run["radius_m"], "tube_probes": len(reference),
                           "max_tube_surface_error_m": float(max(best)), "native_groups": matched})
    return report


def main():
    assert digest(BASE) == BASE_HASH
    controls = read(V21 / "Rebuilt/geometry/manifest.json")
    origin = np.array(controls["assembled_origin_east_up_south_m"])
    grid = Grid(controls["bounds_wsen"], controls["tile_size_m"])
    evidence = read(V21 / "Generation evidence.json")["campus_refinement"]
    gate = evidence["sather_gate"]["frame"]["center"]
    bridge = evidence["surveyed_crossings"]["decks"]["w188434142"]
    stairs, stair_tags = map_line(OUT / "osm-way-1364194328.json", grid)
    centerline, bridge_tags = map_line(OUT / "osm-sather-bridge.json", grid)
    assert stair_tags["highway"] == "steps"
    assert bridge_tags["bridge"] == "yes"
    assert centerline.distance(Point(gate)) < .02

    findings = {
        "baseline_sha256": BASE_HASH,
        "manifest_sha256": digest(V21 / "Rebuilt/geometry/manifest.json"),
        "assembled_origin_east_up_south_m": origin.tolist(),
        "meters_per_stud": controls["meters_per_stud"],
        "supplied_way": "w1364194328",
        "stair_endpoints_grid_east_south_m": list(stairs.coords),
        "stair_to_gate_control_m": stairs.distance(Point(gate)),
        "gate_control_grid_east_south_m": gate,
        "bridge_way": "w188434142",
        "bridge_endpoints_grid_east_south_m": list(centerline.coords),
        "bridge_runs": read_rail_rows(origin, controls["meters_per_stud"],
                                      bridge["surveyed_edge_runs"], grid),
    }
    assert digest(BASE) == BASE_HASH
    (OUT / "native-readback.json").write_text(json.dumps(findings, indent=2) + "\n")


if __name__ == "__main__":
    main()
