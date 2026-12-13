"""Read V20 native triangle intersections and paired LiDAR around Hilgard Way."""
import hashlib
import json
from pathlib import Path

from benchmark_native import geometry_columns, load_place, once
import numpy as np
from shapely import Point
import trimesh
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "ground-photo-campus-v20-verified"
SHA = "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"
CACHE = HERE.parent / "west-creek-bridge-v18"
FLIGHTS = ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")


def main():
    place = once(BASE)
    with place.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == SHA
    source = json.loads((BASE / "Rebuilt/geometry/manifest.json").read_text())
    origin = np.array(source["assembled_origin_east_up_south_m"])
    grid = Grid(source["bounds_wsen"])
    elements = json.loads(Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json").read_text())["elements"]
    ids = {109187418, 6318866, 109187410, 1224670952}
    ways = {e["id"]: e for e in elements if e["type"] == "way" and e["id"] in ids}
    nodes = {e["id"]: e for e in elements if e["type"] == "node"}

    def project(node_id):
        node = nodes[node_id]
        return grid.project(node["lon"], node["lat"])

    a, b = np.array([project(n) for n in ways[109187418]["nodes"]])
    length = float(np.linalg.norm(b - a))
    axis = (b - a) / length
    cross = np.array([-axis[1], axis[0]])
    samples = np.array([(s, t) for s in np.arange(-3, length + 3.01, .25)
                        for t in np.arange(-3, 3.01, .25)])
    grid_probe_count = len(samples)
    stations = np.unique(np.r_[np.arange(-3, length + 3, .1), 0., length])
    banks = np.array([project(n) for n in ways[6318866]["nodes"][-3:]] +
                     [project(n) for n in ways[109187410]["nodes"][:2]]) - a
    centerline = np.interp(stations, banks @ axis, banks @ cross)
    route = np.vstack([np.c_[stations, centerline + offset] for offset in (-.5, 0., .5)])
    samples = np.vstack((samples, route))
    xy = a + samples[:, :1] * axis + samples[:, 1:] * cross
    starts = np.c_[xy[:, 0], np.full(len(xy), 110.), xy[:, 1]]
    directions = np.tile([0., -1., 0.], (len(xy), 1))
    manifest, _, blobs, _, _ = load_place(place)
    tiles = {tile.key for tile in grid.tiles() if tile.polygon.intersects(Point((a+b)/2).buffer(12))}
    native = []
    wood_triangles = []
    for row in manifest["meshes"]:
        if row["node"].removeprefix("Collision-")[:7] not in tiles:
            continue
        columns = geometry_columns(row, blobs[row["key"]])
        vertices = ((columns[0].astype(float) + row["center"]) * manifest["metersPerStud"] + origin)
        coords = vertices[:, :, [0, 2]] - a
        local = np.stack((coords @ axis, coords @ cross, vertices[:, :, 1]), axis=-1)
        keep = ((local.min(axis=1) <= [length + 3.1, 3.1, 110]) &
                (local.max(axis=1) >= [-3.1, -3.1, 60])).all(axis=1)
        if not keep.any():
            continue
        world = vertices[keep]
        if row["node"] == "r03_c02_wood_11":
            wood_triangles = local[keep].tolist()
        mesh = trimesh.Trimesh(world.reshape(-1, 3), np.arange(world.size//3).reshape(-1, 3), process=False)
        locations, rays, _ = mesh.ray.intersects_location(starts, directions, multiple_hits=True)
        native.append(dict(node=row["node"], key=row["key"], material=row.get("material"),
                           walkable=row.get("walkable"), collision_proxy=bool(row.get("collisionProxy")),
                           faces=row["faces"], local_triangles=int(keep.sum()),
                           local_min=local[keep].min(axis=(0,1)).tolist(),
                           local_max=local[keep].max(axis=(0,1)).tolist(),
                           hits=[[int(i), round(float(z), 6)] for i, z in zip(rays, locations.reshape(-1, 3)[:, 1])]))
    flights = {}
    for name in FLIGHTS:
        cloud = np.load(CACHE / f"109187418-{name}.npz")["cloud"]
        delta = cloud[:, :2] - a
        s, t, z = delta @ axis, delta @ cross, cloud[:, 2]
        sort = np.lexsort((z, t, s))
        flights[name] = np.c_[s, t, z][sort][((s >= -3) & (s <= length + 3) &
                                            (abs(t) <= 3) & (z < 72))[sort]].round(4).tolist()
    walking = np.full(len(samples), -np.inf)
    timber = walking.copy()
    for row in native:
        for i, y in row["hits"]:
            if row["walkable"]:
                walking[i] = max(walking[i], y)
            if row["node"] == "r03_c02_wood_11":
                timber[i] = max(timber[i], y)
    lanes = []
    for lane, offset in enumerate((-.5, 0., .5)):
        lane_slice = slice(grid_probe_count + lane * len(stations),
                           grid_probe_count + (lane + 1) * len(stations))
        floor = walking[lane_slice]
        wood = timber[lane_slice]
        hit = np.isfinite(wood)
        lanes.append(dict(offset_m=offset, sample_count=len(floor),
                          collidable_hits=int(np.isfinite(floor).sum()),
                          wood_surface_hits=int(hit.sum()),
                          timber_above_collision=int(((wood > floor + .01) & hit).sum()),
                          timber_below_collision=int(((wood < floor - .01) & hit).sum()),
                          max_adjacent_floor_rise_m=float(np.max(abs(np.diff(floor)))),
                          max_collision_below_wood_m=float(np.max(wood[hit] - floor[hit]))))
    result = dict(baseline=str(place), sha256=SHA, origin=origin.tolist(), bounds=source["bounds_wsen"],
                  a=a.tolist(), b=b.tolist(), axis=axis.tolist(), across=cross.tolist(), length=length,
                  ways={i: dict(tags=w["tags"], coordinates=[project(n) for n in w["nodes"]])
                        for i,w in ways.items()}, samples=samples.tolist(), native=native, flights=flights, true_path_lanes=lanes,
                  local_wood_triangles_station_lateral_elevation=wood_triangles)
    (HERE / "geometry-readback.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    for row in native:
        print(row["node"], row["walkable"], row["collision_proxy"], row["material"], row["local_triangles"],
              len(row["hits"]), np.round(row["local_min"], 3), np.round(row["local_max"], 3))
    print(lanes)
    for k, v in flights.items():
        print(k, len(v))


if __name__ == "__main__":
    main()
