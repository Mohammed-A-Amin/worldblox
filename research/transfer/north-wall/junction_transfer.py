"""Exercise the regular scenery builder on all material-changing service junctions in the grid."""
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import Point, box
import trimesh

from worldblox import mapdata
from worldblox.experiment import mesh_heights
from worldblox.export import scenery_groups, store_glb
from worldblox.grid import Grid
from worldblox.survey import prepare_survey


def run():
    grid = Grid()
    survey = prepare_survey(grid, Path('.cache/worldblox'))
    _, scenery, _ = mapdata.load_map(grid, Path('.cache/osm'))
    rows = []
    for f in scenery.features:
        if f.tags.get('highway') != 'service':
            continue
        kept = mapdata._service_junction_surface(f, scenery, f.geometry)
        cuts = f.geometry.difference(kept).intersection(scenery.bounds)
        if cuts.area < .1:
            continue
        xy = np.array(cuts.representative_point().coords[0])
        extent = cuts.envelope.buffer(12).envelope
        x, z = np.meshgrid(np.arange(np.floor(cuts.bounds[0]), cuts.bounds[2], .4),
                           np.arange(np.floor(cuts.bounds[1]), cuts.bounds[3], .4))
        probes = np.column_stack((x.ravel(), z.ravel()))
        probes = probes[shapely.contains_xy(cuts.buffer(-.05), *probes.T)]
        row = dict(service=f.id, material=f.material, overlap_m2=cuts.area, probes=len(probes))
        for version in ('before', 'after'):
            context = patch.object(mapdata, '_service_junction_surface', lambda f,s,g:g) if version == 'before' else nullcontext()
            with context:
                meshes = scenery_groups(mapdata.build_scenery(scenery, extent, survey))
                stage = trimesh.Scene()
                for i, (mat, mesh) in enumerate(meshes):
                    stage.add_geometry(mesh, node_name=f'{mat}_{i}')
            folder = Path('build/berkeley-junction-transfer') / f.id / version
            folder.mkdir(parents=True, exist_ok=True)
            store_glb(stage, folder/'campus.glb')
            scene = trimesh.load_scene(folder/'campus.glb', process=False)
            hits = np.zeros(len(probes), dtype=bool)
            through_hits = hits.copy()
            for name in scene.graph.nodes_geometry:
                material = name.rsplit('_', 1)[0]
                if material in ('concrete', 'asphalt'):
                    _, key = scene.graph[name]
                    target = hits if material == f.material else through_hits
                    target |= np.isfinite(mesh_heights(scene.geometry[key], probes))
            row[version+'_through_material_hits'] = int(through_hits.sum())
            row[version+'_service_material_hits'] = int(hits.sum())
            eye = xy + [5, 7]
            camera = dict(eye=[eye[0],float(survey.ground(*eye))+1.65,eye[1]],
                          target=[xy[0],float(survey.ground(*xy))+.2,xy[1]])
            (folder/'cameras.json').write_text(json.dumps([camera]))
        rows.append(row)
    print(json.dumps(rows,indent=2))


if __name__ == '__main__':
    run()
