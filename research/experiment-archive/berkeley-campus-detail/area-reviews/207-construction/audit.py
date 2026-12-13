"""Measure packed and two-flight evidence at the longer creek crossing."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, Point
import trimesh

from benchmark_native import geometry_columns, load_place, once
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "west-creek-bridge-v18"
BASE = HERE.parents[1] / "ground-photo-campus-v20-verified"
PROFILE = json.loads((ARCHIVE / "1224670952.json").read_text())
MAP = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
FRAME = json.loads((BASE / "Rebuilt/geometry/manifest.json").read_text())
ORIGIN = np.asarray(FRAME["assembled_origin_east_up_south_m"])
SCALE = FRAME["meters_per_stud"]
GRID = Grid(FRAME["bounds_wsen"])


def path():
    elements = json.loads(MAP.read_bytes())["elements"]
    ids = (1224670951, 1224670952, 25927772)
    ways = {row["id"]: row for row in elements if row["type"] == "way" and row["id"] in ids}
    nodes = {row["id"]: GRID.project(row["lon"], row["lat"]) for row in elements if row["type"] == "node"}
    approach, span, exit_path = (ways[way]["nodes"] for way in ids)
    assert approach[-1] == span[0] and span[-1] == exit_path[0]
    line = LineString([nodes[key] for key in approach[:-1] + span + exit_path[1:3]])
    start = line.project(Point(nodes[span[0]]))
    end = line.project(Point(nodes[span[-1]]))
    assert np.allclose([nodes[key] for key in span], PROFILE["points"])
    return line, start, end, ways


def packed_hits(loaded, sites):
    manifest, _, blobs, _, _ = loaded
    low, high = sites.min(axis=0) - 1, sites.max(axis=0) + 1
    tiles = {t.key for t in GRID.tiles() if t.polygon.intersects(LineString(sites).buffer(3))}
    rows = []
    for row in manifest["meshes"]:
        if row["node"].removeprefix("Collision-")[:7] not in tiles:
            continue
        faces = (geometry_columns(row, blobs[row["key"]])[0].astype(float) + row["center"]) * SCALE + ORIGIN
        xy = faces[:, :, [0, 2]]
        keep = ((xy.min(axis=1) <= high) & (xy.max(axis=1) >= low)).all(axis=1)
        faces = faces[keep]
        if not len(faces):
            continue
        verts = faces.reshape(-1, 3)
        mesh = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), process=False)
        top = mesh_heights(mesh, sites)
        # Capture lower faces too, so roof or canopy hits cannot mask a deck below.
        rays = np.column_stack((sites[:, 0], np.full(len(sites), 125.), sites[:, 1]))
        hits, indices, _ = mesh.ray.intersects_location(
            rays, np.tile([0., -1., 0.], (len(sites), 1)), multiple_hits=True
        )
        if len(indices):
            rows.append(dict(node=row["node"], key=row["key"], faces=row["faces"],
                             walkable=bool(row.get("walkable")), proxy=bool(row.get("collisionProxy")),
                             local_bounds_m=[verts.min(axis=0).tolist(), verts.max(axis=0).tolist()],
                             maps=row["maps"],
                             hits=[[int(i), round(float(y), 4)] for i, y in sorted(zip(indices, hits[:, 1]))],
                             top=[round(float(v), 4) if np.isfinite(v) else None for v in top]))
    return rows


def lane_sites(line, samples, offsets):
    centers = np.array([line.interpolate(s).coords[0] for s in samples])
    direction = np.array([np.subtract(line.interpolate(s+.04).coords[0], line.interpolate(s-.04).coords[0])
                          for s in samples])
    normal = direction[:, ::-1] * [-1, 1] / np.linalg.norm(direction, axis=1)[:, None]
    return np.concatenate([centers + normal * offset for offset in offsets])


def collision_trial(loaded, line, start, end, offsets):
    span = end - start
    stations = np.unique(np.r_[np.linspace(-1., span+1., 242), 0., span])
    count = len(stations)
    rows = packed_hits(loaded, lane_sites(line, start + stations, offsets))
    result = []
    for lane, offset in enumerate(offsets):
        first, last = lane*count, (lane+1)*count
        wood = next(row for row in rows if row["node"] == "r03_c02_wood_11")
        deck = np.array(wood["top"][first:last], dtype=float)
        floor_rows = [row for row in rows if row["walkable"] and
                      ("_asphalt_" in row["node"] or row["node"].endswith("_ground"))]
        floor = np.fmax.reduce([np.array(row["top"][first:last], dtype=float) for row in floor_rows])
        naive = np.fmax(deck, floor)
        buried = np.flatnonzero(deck < floor - .05)
        low_hits = []
        for row in rows:
            if not row["walkable"] or row in floor_rows:
                continue
            for idx, height in row["hits"]:
                if first <= idx < last and .05 < height - naive[idx-first] < 2.15:
                    low_hits.append([row["node"], float(stations[idx-first]), height])
        result.append(dict(lateral_m=offset, samples=count, visual_deck_hits=int(np.isfinite(deck).sum()),
                           deck_buried_over_5cm_samples=len(buried),
                           buried_station_range_m=stations[buried[[0,-1]]].tolist() if len(buried) else None,
                           max_burial_m=float(np.nanmax(floor-deck)),
                           largest_adjacent_floor_change_m=float(np.nanmax(abs(np.diff(naive)))),
                           low_overhead_face_hits=low_hits))
    return result


def main():
    line, start, end, ways = path()
    stations = np.r_[-1., np.arange(0., end-start, 1.), end-start, end-start+1.]
    lanes = [-.75, 0., .75]
    sites = lane_sites(line, start + stations, lanes)
    surveys = {}
    for flight, _, _ in PROFILE["flight_counts"]:
        crop = ARCHIVE / f"1224670952-{flight}.npz"
        cloud = np.load(crop)["cloud"]
        trees = cKDTree(cloud[:, :2])
        bins = []
        for neighbors in trees.query_ball_point(sites, .55):
            z = np.sort(cloud[neighbors, 2])
            groups = np.split(z, np.flatnonzero(np.diff(z) > .18) + 1)
            bins.append([[len(g), round(float(np.median(g)), 3)] for g in groups if len(g)])
        surveys[flight] = dict(crop=crop.name, returns=len(cloud), modes=bins)
    place = once(BASE)
    with place.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"
    loaded = load_place(place)
    runtime = loaded[-1]["build"]
    assert b"info.walkable == true" in runtime and b"if info.collisionProxy" in runtime
    result = dict(baseline=str(place.resolve()), baseline_sha256=digest, bounds_wsen=FRAME["bounds_wsen"],
                  origin=ORIGIN.tolist(), scale=SCALE, ways=ways, stations_m=stations.tolist(),
                  lane_offsets_m=lanes, sites_east_south_m=sites.tolist(), surveys=surveys,
                  packed=packed_hits(loaded, sites), collision_flag_trial=collision_trial(loaded, line, start, end, lanes))
    (HERE / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
