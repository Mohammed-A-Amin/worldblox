"""Audit one connected route between exported door nodes on the campus GLB."""
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

folder = Path("build/global-linear-seating/berkeley")
manifest = json.loads((folder / "manifest.json").read_bytes())
origin = np.array(manifest["assembled_origin_east_up_south_m"])
grid = Grid(manifest["bounds_wsen"])
_, scenery, sources = load_map(grid, Path(".cache/osm"))
pinned = json.loads((folder / "sources.json").read_bytes())["map"]["responses_sha256"]
assert sources["responses_sha256"] == pinned
objects = {}
for url, digest in pinned.items():
    key = hashlib.sha256(url.encode()).hexdigest()[:24]
    raw = Path(f".cache/osm/{key}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    objects.update({(e["type"], e["id"]): e for e in json.loads(raw)["elements"]})

doors = {d["osm_node"]: (d, f) for f in manifest["features"] for p in f["pieces"] for d in p.get("mapped_doors", [])}
graph = nx.Graph()
for f in scenery.features:
    if f.kind not in {"road", "steps", "bridge"} or f.tags.get("highway") not in {"pedestrian", "footway", "steps", "path"}:
        continue
    if f.tags.get("access") in {"no", "private"} or f.tags.get("area") == "yes":
        continue
    nodes = objects["way", int(f.id[1:])]["nodes"]
    for node in nodes:
        pt = objects["node", node]
        xy = np.array(grid.project(pt["lon"], pt["lat"]))
        if 0 <= xy[0] <= grid.width and 0 <= xy[1] <= grid.height:
            graph.add_node(node, xy=xy)
    for u, v in zip(nodes, nodes[1:]):
        if u in graph and v in graph and u != v:
            length = np.linalg.norm(graph.nodes[u]["xy"] - graph.nodes[v]["xy"])
            if length > 0:
                graph.add_edge(u, v, length=length, feature=f)

choices = []
for u in sorted(doors.keys() & graph.nodes):
    for v, distance in nx.single_source_dijkstra_path_length(graph, u, 500, weight="length").items():
        if v in doors and u < v and doors[u][1]["id"] != doors[v][1]["id"]:
            choices.append((distance, u, v))
length, u, v = max(choices)
nodes = nx.shortest_path(graph, u, v, weight="length")
points, materials, ways = [], [], []
stations = [0.]
for a, b in zip(nodes, nodes[1:]):
    edge = graph[a][b]
    f = edge["feature"]
    start, end = (graph.nodes[n]["xy"] for n in (a, b))
    span = edge["length"]
    n = int(np.ceil(span / 0.25))
    points.extend(start + (end - start) * t / n for t in range(n))
    offset = stations[-1]
    stations.extend(offset + span * t / n for t in range(1, n + 1))
    materials.extend([f.material] * n)
    ways.extend([f.id] * n)
points.append(graph.nodes[v]["xy"])
materials.append(materials[-1])
ways.append(ways[-1])
points = np.array(points)
tangent = np.gradient(points, axis=0)
tangent /= np.linalg.norm(tangent, axis=1)[:, None]
normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
offsets = (0., -.5, .5)
local = np.concatenate([points + offset * normal - origin[[0, 2]] for offset in offsets])
scene = trimesh.load(folder / "campus.glb", process=False)
def sample(select):
    parts = []
    for node in scene.graph.nodes_geometry:
        if select(node):
            matrix, key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(matrix)
            parts.append(mesh)
    if not parts:
        return np.full(len(local), np.nan)
    return mesh_heights(trimesh.util.concatenate(parts), local)

ground = sample(lambda n: n.endswith("_ground"))
top = np.full(len(local), np.nan)
for material in set(materials):
    indices = np.tile(np.array(materials) == material, len(offsets))
    heights = sample(lambda n: n.rsplit("_", 2)[-2] == material)
    top[indices] = heights[indices]
visible = np.isfinite(top) & (top >= ground - 0.015)
width_report = {}
for offset, column in zip(offsets, visible.reshape(len(offsets), -1)):
    width_report[str(offset)] = dict(samples=len(column), exposed=int(column.sum()))
all_three = int(visible.reshape(len(offsets), -1).all(axis=0).sum())
ground, top, visible = (a[:len(points)] for a in (ground, top, visible))
bad = np.flatnonzero(~visible)
jumps = np.flatnonzero(visible[:-1] & visible[1:] & (np.abs(np.diff(top)) > .22))
def spot(i):
    return dict(station_m=round(stations[i], 2), way=ways[i], east_south_m=points[i].round(2).tolist())
def endpoint(node, i):
    door, feature = doors[node]
    return dict(building=feature["name"] or feature["id"], door_node=node,
                modeled_threshold_minus_paving_m=round(door["threshold_elevation_m"] - (top[i] + origin[1]), 3) if np.isfinite(top[i]) else None)
report = dict(start=endpoint(u, 0), end=endpoint(v, -1), selection="Longest shortest route up to 500 m between connected doors on distinct exported buildings",
              lateral_offsets_m=width_report, all_three_exposed=all_three, eligible_pairs=len(choices), length_m=round(length, 2), tiles=len(set(map(tuple, (points // grid.tile_size).astype(int)))),
              ways=len(set(ways)), probes=len(points), visible_surface=int(visible.sum()), no_material_hit=int(np.isnan(top).sum()),
              buried=int((np.isfinite(top) & (top < ground-.015)).sum()), suspect_height_steps=[spot(i) for i in jumps],
              failed_runs=[dict(first=spot(group[0]),last=spot(group[-1]),probes=len(group)) for group in np.split(bad,np.where(np.diff(bad)>1)[0]+1) if len(group)])
for node, label, i in [(u, "start", 1), (v, "end", -2)]:
    report[label]["adjacent_probe_distance_m"] = round(min(stations[i], length-stations[i]), 3)
    report[label]["threshold_minus_adjacent_paving_m"] = round(float(doors[node][0]["threshold_elevation_m"] - top[i] - origin[1]), 3) if np.isfinite(top[i]) else None
Path(__file__).with_name("results.json").write_text(json.dumps(report, indent=2)+"\n")
print({k:v for k,v in report.items() if k not in ("failed_runs","suspect_height_steps")}, len(jumps), "height flags")
