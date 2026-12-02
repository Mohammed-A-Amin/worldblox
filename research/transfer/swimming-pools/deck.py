"""Compare nearby deck-height returns with the highest exported surface at the same XY."""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh

from grade import samples
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def grade_deck(folder):
    manifest = json.loads((folder / 'manifest.json').read_text())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    _, scenery, _ = load_map(grid, Path('.cache/osm'))
    survey = prepare_survey(grid, Path('.cache/worldblox'))
    changes = json.loads((folder / 'changes.json').read_text())
    scene = trimesh.load_scene(folder / 'campus.glb', process=False)
    results = {}
    for change in changes.values():
        poly = next(f.geometry for f in scenery.features if f.id == change['feature'])
        ring = poly.buffer(2).difference(poly)
        xy = samples(ring)
        height = np.full(len(xy), np.nan)
        for node in scene.graph.nodes_geometry:
            transform, key = scene.graph[node]
            offset = origin + transform[:3, 3]
            mesh = scene.geometry[key]
            bounds = shapely.box(*(mesh.bounds[:, [0,2]] + offset[[0,2]]).ravel())
            if bounds.intersects(ring):
                height = np.fmax(height, mesh_heights(mesh, xy - offset[[0,2]]) + offset[1])
        ref = survey.reference_surface(*xy.T)
        mask = np.isfinite(height) & (abs(ref - change['surface']) < .5)
        diff = height[mask] - ref[mask]
        results[change['feature']] = dict(sites=len(xy), deck_height_pairs=len(diff),
            below_by_over_one_m=int((diff < -1).sum()), above_by_over_one_m=int((diff > 1).sum()),
            within_half_m=int((abs(diff) <= .5).sum()), median_signed_difference_m=float(np.median(diff)))
    return results


if __name__ == '__main__':
    print(json.dumps(grade_deck(Path(sys.argv[1])), indent=2))
