"""Trace explicitly connected outdoor entrances to their nearest mapped crossing."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import networkx as nx
import numpy as np
import trimesh
from shapely.geometry import LineString, Point

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _outdoor


def mapped_routes(folder, grid):
    objects = {}
    sources = json.loads((folder / "sources.json").read_bytes())["map"]["responses_sha256"]
    for url, digest in sources.items():
        key = sha256(url.encode()).hexdigest()[:24]
        raw = Path(f".cache/osm/{key}.json").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Snapshot mismatch for {url}")
        for obj in json.loads(raw)["elements"]:
            objects[obj["type"], obj["id"]] = obj
    positions, entrances, crossings = {}, set(), set()
    for (kind, i), obj in objects.items():
        if kind != "node":
            continue
        xy = grid.project(obj["lon"], obj["lat"])
        if not grid.polygon.covers(Point(xy)):
            continue
        positions[i] = xy
        tags = obj.get("tags", {})
        if not _outdoor(tags) or tags.get("level", "0") != "0":
            continue
        if tags.get("entrance", "no") not in ("no", "emergency", "exit"):
            entrances.add(i)
        if tags.get("highway") == "crossing":
            crossings.add(i)
    graph = nx.Graph()
    for (kind, _), obj in objects.items():
        tags = obj.get("tags", {})
        if kind != "way" or tags.get("highway") not in ("path", "pedestrian", "footway", "steps"):
            continue
        if not _outdoor(tags) or tags.get("area") == "yes" or tags.get("bridge", "no") != "no":
            continue
        if tags.get("level", "0") != "0" or tags.get("layer", "0") != "0":
            continue
        if tags.get("footway") == "crossing" and len(obj["nodes"]) >= 2:
            crossings.update((obj["nodes"][0], obj["nodes"][-1]))
        for a, b in zip(obj["nodes"], obj["nodes"][1:]):
            if a in positions and b in positions and a != b:
                graph.add_edge(a, b, weight=float(np.linalg.norm(np.subtract(positions[a], positions[b]))))
    starts = sorted(crossings.intersection(graph))
    paths = nx.multi_source_dijkstra_path(graph, starts, weight="weight") if starts else {}
    routes = []
    for entrance in sorted(entrances.intersection(paths)):
        path = paths[entrance][::-1]
        if len(path) > 1:
            line = LineString([positions[i] for i in path])
            if line.length:
                routes.append((entrance, path[-1], line))
    return dict(mapped_entrances=len(entrances), on_walk_graph=len(entrances.intersection(graph)),
                crossings_on_graph=len(starts)), routes


def grade(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"])
    summary, routes = mapped_routes(folder, grid)
    measures, samples = [], []
    for _, _, line in routes:
        distances = np.linspace(0, line.length, int(np.ceil(line.length / 0.5)) + 1)
        measures.append(distances)
        for d in distances:
            center = np.array(line.interpolate(d).coords[0])
            before = line.interpolate(max(0, d - 0.05))
            after = line.interpolate(min(line.length, d + 0.05))
            tangent = np.subtract(after.coords[0], before.coords[0])
            length = np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]]) / length if length else np.zeros(2)
            samples.extend((center, center - 0.45 * normal, center + 0.45 * normal))
    rows = []
    if samples:
        xy = np.array(samples)
        ground, surface = np.full(len(xy), np.nan), np.full(len(xy), np.nan)
        scene = trimesh.load(folder / "campus.glb", process=False)
        for node in scene.graph.nodes_geometry:
            land = node.endswith("_ground")
            if not land and not re.search(r"_(asphalt|concrete|brick|pavers|gravel|paint_white)_\d+$", node):
                continue
            transform, key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(transform)
            mesh.apply_translation(manifest["assembled_origin_east_up_south_m"])
            lo, hi = mesh.bounds[:, [0, 2]]
            inside = ((xy >= lo) & (xy <= hi)).all(axis=1)
            if inside.any():
                heights = ground if land else surface
                heights[inside] = np.fmax(heights[inside], mesh_heights(mesh, xy[inside]))
        start = 0
        for (entrance, crossing, _), distance in zip(routes, measures):
            sl = slice(start, start + 3 * len(distance))
            relief = surface[sl] - ground[sl]
            lanes = ((relief >= -0.02) & (relief <= 0.30)).reshape(-1, 3)
            supported = lanes[:, 0]
            interior = (distance >= 0.5) & ((distance[-1] - distance) >= 0.5)
            misses = np.flatnonzero(~supported)
            rows.append(dict(entrance=entrance, crossing=crossing, length_m=round(distance[-1], 2),
                             samples=len(distance), supported=int(supported.sum()),
                             interior_samples=int(interior.sum()),
                             interior_center_misses=int((~supported & interior).sum()),
                             interior_width_misses=int((~lanes.all(axis=1) & interior).sum()),
                             first_failed_sample_m=round(distance[misses[0]], 2) if misses.size else None))
            start += 3 * len(distance)
    summary.update(routes=len(rows), fully_supported=sum(r["supported"] == r["samples"] for r in rows),
                   supported=sum(r["supported"] for r in rows), samples=sum(r["samples"] for r in rows))
    return dict(export=folder.name, bounds=grid.bounds, summary=summary, routes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = [grade(folder) for folder in args.exports]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        print(result["export"], result["summary"])
