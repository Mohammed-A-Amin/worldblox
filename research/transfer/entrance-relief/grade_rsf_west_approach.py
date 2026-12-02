"""Measure the top walking surface at the stair returns and along its mapped connector."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from returns_fit import extract
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def walking_height(scene, xy, origin):
    heights = np.full(len(xy), np.nan)
    for node in scene.graph.nodes_geometry:
        if node.rsplit('_', 2)[-2] not in {'concrete', 'pavers', 'brick', 'gravel', 'asphalt'} and not node.endswith('_ground'):
            continue
        transform, key = scene.graph[node]
        offset = transform[:3, 3] + origin
        assert np.allclose(transform[:3, :3], np.eye(3))
        local = xy - offset[[0, 2]]
        mesh = scene.geometry[key]
        inside = ((local >= mesh.bounds[0, [0, 2]]) & (local <= mesh.bounds[1, [0, 2]])).all(axis=1)
        if inside.any():
            heights[inside] = np.fmax(heights[inside], mesh_heights(mesh, local[inside]) + offset[1])
    return heights


def run(candidate):
    base = Path('build/campus-rsf-gallery')
    m = json.loads((base / 'manifest.json').read_bytes())
    grid = Grid(m['bounds_wsen'])
    _, scenery, source = load_map(grid, Path('.cache/osm'), building_passages=True)
    assert source['responses_sha256'] == json.loads((base / 'sources.json').read_bytes())['map']['responses_sha256']
    route = {f.id: f for f in scenery.features}
    steps = route['w1345304264']
    line = steps.centerline
    a, b = np.array(line.coords)
    direction = (b - a) / line.length
    ref = extract(grid, steps.geometry.buffer(.4), 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018',
                  classes=(0, 1, 2, 6, 8), point_source_ids=True)
    along = (ref[:, :2] - a) @ direction
    across = (ref[:, :2] - a) @ (direction[::-1] * [-1, 1])
    ref = ref[(along > 0) & (along < line.length) & (abs(across) < min(.65, .45 * steps.geometry.area / line.length))
              & (abs(ref[:, 2] - 72.73) < .8) & (ref[:, 3] == ref[:, 4])]
    connector = route['w1345304263'].centerline
    xy = np.array([connector.interpolate(d).coords[0] for d in np.arange(.05, connector.length, .10)])
    tile = next(t for t in m['tiles'] if t['id'] == 'r05_c02')
    origin = np.array(m['assembled_origin_east_up_south_m']) + tile['translation_in_assembled_m']
    result = {}
    for folder in (base, candidate):
        scene = trimesh.load_scene(folder / tile['glb'], process=False)
        err = walking_height(scene, ref[:, :2], origin) - ref[:, 2]
        z = walking_height(scene, xy, origin)
        result[folder.name] = dict(stair_reference_points=len(err), stair_mae_m=float(abs(err).mean()),
            connector_probes=len(z), connector_height_range_m=[float(z.min()), float(z.max())],
            connector_max_adjacent_jump_m=float(abs(np.diff(z)).max()), connector_heights_m=z.round(3).tolist())
    return result


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
