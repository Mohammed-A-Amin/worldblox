"""Read both host meshes, score the child and the rest of its roof, and place a fixed roof-level camera."""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh

from observe import lattice, outlines
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.survey import prepare_survey

folders = [Path(arg) for arg in sys.argv[1:]]
meta = json.loads((folders[0]/'manifest.json').read_bytes())
origin = np.array(meta['assembled_origin_east_up_south_m'])
grid = Grid(meta['bounds_wsen'])
sources = json.loads((folders[0]/'sources.json').read_bytes())['map']['responses_sha256']
survey = prepare_survey(grid, Path('.cache/worldblox'), source='alameda')
fid = 1011972762  # Host implicated by P67's independent ray attribution.
poly = next(p for i,p,t in outlines(grid,sources) if i == fid)
results = {}
for folder in folders:
    scene = trimesh.load(folder/'campus.glb',process=False)
    def world_mesh(node):
        tr,key = scene.graph[node]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(tr)
        mesh.apply_translation(origin)
        return mesh
    host = world_mesh('r02_c04_r21101300_0_0_0_building')
    panels = [world_mesh(n) for n in scene.graph.nodes_geometry if '_skylight' in n and str(fid) in n]
    low, high = host.bounds[:,[0,2]]
    whole = shapely.box(*low,*high)
    areas = {'interior':poly.buffer(-.35), 'surround':poly.buffer(2).difference(poly.buffer(.5)),
             'roof_beyond_2m':whole.difference(poly.buffer(2))}
    scores = {}
    for k,area in areas.items():
        xy = lattice(area)
        roof = mesh_heights(host,xy)
        panel = np.fmax.reduce([mesh_heights(g,xy) for g in panels])
        ref = survey.reference_surface(*xy.T)
        valid = np.isfinite(roof+ref)
        actual = np.fmax(roof,panel)
        scores[k] = dict(pairs=int(valid.sum()),mean_abs_m=float(np.abs(actual[valid]-ref[valid]).mean()),
                         panel_visible=int(np.sum(valid & (panel >= roof-.01))))
    results[folder.name] = scores
c = np.array(poly.centroid.coords[0])
eye = c + [8,5]
y = float(survey.surface(*c))
camera = [dict(eye=([eye[0],y+1.5,eye[1]]-origin).tolist(), target=([c[0],y-.2,c[1]]-origin).tolist())]
(folders[-1]/'cameras.json').write_text(json.dumps(camera,indent=2)+'\n')
Path(__file__).with_name('host-results.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results, indent=2))
