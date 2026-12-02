"""Probe the five placed Davis House openings on the assembled before/after meshes."""
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh


def readback(package, edge, probes):
    scene = trimesh.load_scene(package / "campus.glb", process=False)
    manifest = json.loads((package / "manifest.json").read_bytes())
    host, = edge["members"]
    nodes = [node for node in scene.graph.nodes_geometry if "_" + host + "_" in node]
    mesh = _world_mesh(scene, nodes, np.array(manifest["assembled_origin_east_up_south_m"]))
    axis, outward, start = map(np.asarray, (edge["axis"], edge["outward"], edge["start"]))
    station, height = np.array([p["location"] for p in probes]).T
    xz = start + station[:, None] * axis + 3 * outward
    directions = np.tile([-outward[0], 0, -outward[1]], (len(xz), 1))
    hits, rays, _ = mesh.ray.intersects_location(np.c_[xz[:, 0], height, xz[:, 1]], directions,
                                                 multiple_hits=False)
    values = [None] * len(probes)
    for point, index in zip(hits, rays):
        values[index] = float((point[[0, 2]] - start) @ outward)
    return values


def main():
    directory = Path(__file__).parent
    edge = json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]["w185769363-e0006"]
    openings = json.loads((directory / "davis-photo-fit.json").read_bytes())["inferred_openings"]
    probes = []
    for index, item in enumerate(openings):
        left, bottom, right, top = item["bounds"]
        if left < 0 or right > edge["length_m"]:
            continue
        width = right - left
        stations = [("pane", left + 0.17 * width, .018), ("rim", left + .03, .14),
                    ("mullion", left + width / (3 if width > 2.8 else 2), .085)]
        for name, station, expected in stations:
            probes.append(dict(opening=index, part=name, expected_m=expected,
                               location=[station, bottom + .53 * (top - bottom)]))
    for label, name in (("before", "campus-matched-terminal-risers"), ("after", "campus-bancroft-photo-plane")):
        values = readback(Path("build") / name, edge, probes)
        for row, value in zip(probes, values):
            row[label] = value
    print(json.dumps(probes, indent=2))


if __name__ == "__main__":
    main()
