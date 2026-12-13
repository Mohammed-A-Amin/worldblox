"""Read frozen Kleeberger Field House geometry and record the evidence hold."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, open_mapping
from native_doe_north_portico import _native_blob, _verify_mesh
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces

OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / "ground-photo-campus-v20-verified"
BASE = RELEASE / "Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
GEOMETRY = RELEASE / "Rebuilt/geometry"
FEATURE = "w24025443"
FROZEN = "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"


def readback():
    with BASE.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == FROZEN
    manifest = json.loads((GEOMETRY / "manifest.json").read_text())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scale = manifest["meters_per_stud"]
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    osm = json.loads((OUT / "osm-way.json").read_text())["elements"]
    nodes = {n["id"]: n for n in osm if n["type"] == "node"}
    way = next(e for e in osm if e["type"] == "way")
    outline = np.array([grid.project(nodes[n]["lon"], nodes[n]["lat"]) for n in way["nodes"]])
    meshes = []
    with open_mapping(BASE) as mapping:
        meta = field(mapping, "manifest")[2]
        assert meta["metersPerStud"] == scale
        for row in meta["meshes"]:
            if FEATURE not in row["node"]:
                continue
            blob = _native_blob(ET.fromstring(group_bytes(mapping, "Geometry", row["key"])))
            _verify_mesh(row, blob, meta)
            points = (geometry_columns(row, blob)[0] + row["center"]) * scale + origin
            assert points.shape == (row["faces"], 3, 3)
            meshes.append({**row, "packed_sha256": sha256(blob).hexdigest(),
                           "grid_min_east_up_south_m": points.min(axis=(0, 1)).tolist(),
                           "grid_max_east_up_south_m": points.max(axis=(0, 1)).tolist()})
            if row["node"].endswith("-wall-finish"):
                wall_points = points
    assert len(meshes) == 5

    controls = {}
    for name, a, b in (
        ("north_evans_diamond", 0, 1),
        ("west_edwards_stadium", 6, 7),
        ("east_rsf_passage", 1, 4),
    ):
        start, end = outline[[a, b]]
        run = end - start
        length = np.linalg.norm(run)
        tangent = run / length
        outward = np.array([tangent[1], -tangent[0]])
        midpoint = (start + end) / 2
        probe = midpoint + outward * 0.5
        tile = next(
            t for t in manifest["tiles"]
            if np.all(probe >= t["bounds_east_south_m"][:2])
            and np.all(probe < t["bounds_east_south_m"][2:])
        )
        surface = TerrainFaces(
            tile["bounds_east_south_m"], np.load(GEOMETRY / f"terrain/{tile['id']}.npy")
        )
        corners = wall_points[:, :, (0, 2)] - start
        all_stations = corners @ tangent
        within_wall = np.all(
            (np.abs(corners @ outward) < 0.035)
            & (all_stations >= -0.035)
            & (all_stations <= length + 0.035),
            axis=1,
        )
        stations = all_stations[within_wall]
        local_y = wall_points[within_wall, :, 1]
        assert len(local_y)
        controls[name] = {
            "osm_node_ids": [way["nodes"][a], way["nodes"][b]],
            "grid_endpoints_east_south_m": [start.tolist(), end.tolist()],
            "osm_length_m": float(length),
            "outward_east_south": outward.tolist(),
            "terrain_tile": tile["id"],
            "terrain_probe_grid_east_south_m": probe.tolist(),
            "terrain_probe_elevation_m": float(surface.height(probe[None, :])[0]),
            "packed_wall_faces_within_35_mm_of_osm_line": len(local_y),
            "packed_wall_face_station_range_m": [float(stations.min()), float(stations.max())],
            "packed_wall_face_elevation_range_m": [float(local_y.min()), float(local_y.max())],
        }
    surveyed_band = next(f for f in manifest["features"] if f["id"] == FEATURE)[
        "pieces"][0]["surveyed_wall_bands"]
    return {
        "base_sha256": FROZEN, "bounds_wsen": manifest["bounds_wsen"],
        "assembled_origin_east_up_south_m": origin.tolist(), "meters_per_stud": scale,
        "osm_way_version": way["version"], "osm_entrance_tags_on_outline": sum(
            "entrance" in (n.get("tags") or {}) for n in nodes.values()),
        "mesh_readback": meshes, "park_side_controls": controls,
        "existing_surveyed_wall_bands": surveyed_band,
    }


if __name__ == "__main__":
    out = OUT / "geometry-readback.json"
    out.write_text(json.dumps(readback(), indent=2, allow_nan=False) + "\n")
