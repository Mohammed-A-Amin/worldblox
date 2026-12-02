"""Profile a mapped route against the exported envelope, ground, and two survey flights."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree

from returns_fit import extract
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def profile(folder, way, feature, flights):
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    grid = Grid(manifest['bounds_wsen'])
    buildings, scenery, sources = load_map(grid, Path('.cache/osm'), building_passages=True)
    assert sources['responses_sha256'] == json.loads((folder / 'sources.json').read_bytes())['map']['responses_sha256']
    path = next(f for f in scenery.features if f.id == way)
    poly = next(p for fid, p, _ in buildings if fid == feature)
    parts = shapely.get_parts(path.centerline.intersection(poly.buffer(-.12)))
    line = max((p for p in parts if p.geom_type == 'LineString'), key=lambda p: p.length)
    stations = np.arange(.5, line.length, 1.)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, stations))
    scene = trimesh.load_scene(folder / 'campus.glb', process=False)
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    owners = feature_nodes(scene, manifest['features'], None)
    shell = _world_mesh(scene, [n for n in owners[feature] if n.endswith('_building')], origin)
    roof = mesh_heights(shell, xy)
    ground = np.full(len(xy), np.nan)
    for node in scene.graph.nodes_geometry:
        if not node.endswith('_ground'):
            continue
        mesh = _world_mesh(scene, [node], origin)
        lo, hi = mesh.bounds[:, [0, 2]]
        mask = ((xy >= lo) & (xy <= hi)).all(axis=1)
        if mask.any():
            ground[mask] = np.fmax(ground[mask], mesh_heights(mesh, xy[mask]))
    if not np.isfinite(roof + ground).all():
        raise ValueError('Incomplete sampling of the source meshes')
    result = dict(way=way, tags=path.tags, building=feature, length_m=line.length, stations_m=stations.tolist(),
                  model_ground_m=ground.round(2).tolist(), model_top_m=roof.round(2).tolist(), flights={})
    for flight in flights:
        pts = extract(grid, line.buffer(2), flight, classes=(0, 1, 2, 6, 8))
        rows = []
        for idx, ids in enumerate(cKDTree(pts[:, :2]).query_ball_point(xy, 1.)):
            heights = pts[ids, 2]
            rows.append(dict(count=len(ids), near_ground=int(sum(abs(heights-ground[idx]) < .5)),
                             near_top=int(sum(abs(heights-roof[idx]) < .5)),
                             height_quantiles=np.quantile(heights,[.1,.5,.9]).round(2).tolist() if ids else []))
        result['flights'][flight] = rows
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    for name in ('way','feature'):
        p.add_argument(name)
    p.add_argument('flights',nargs=2)
    print(json.dumps(profile(**vars(p.parse_args())), indent=2))
