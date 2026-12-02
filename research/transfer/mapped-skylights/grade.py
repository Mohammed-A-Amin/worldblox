"""Check the exported tops against the older flight inside mapped skylights."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh

from observe import outlines,lattice
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.survey import prepare_survey
from worldblox.terrain import TerrainFaces

folders=[Path(f) for f in sys.argv[1:]]
meta=json.loads((folders[0]/'manifest.json').read_bytes())
grid=Grid(meta['bounds_wsen']);ref=prepare_survey(grid,Path('.cache/worldblox'),source='alameda')
sources=json.loads((folders[0]/'sources.json').read_bytes())['map']['responses_sha256']
features=list(outlines(grid,sources))
xy=np.concatenate([lattice(p.buffer(-.35)) for _,p,_ in features])
ids=np.concatenate([np.full(len(lattice(p.buffer(-.35))),fid) for fid,p,_ in features])
eligible=np.isin(ids,[fid for fid,p,t in features if 'fixme' not in t])
truth=ref.reference_surface(*xy.T)
report={}
for folder in folders:
    glb=trimesh.load(folder/'campus.glb',process=False)
    top=np.full(len(xy),np.nan); glass=top.copy()
    for node in glb.graph.nodes_geometry:
        is_glass='_skylight' in node
        if not is_glass and not node.endswith(('_building','_ground')) and not any('_'+m+'_' in node for m in ('concrete','brick','asphalt','grass','stone','pavers','gravel')):
            continue
        tr,key=glb.graph[node];mesh=glb.geometry[key].copy()
        mesh.apply_transform(tr);mesh.apply_translation(meta['assembled_origin_east_up_south_m'])
        lo,hi=mesh.bounds[:,[0,2]]
        inside=((xy>=lo)&(xy<=hi)).all(axis=1)
        if inside.any():
            h=mesh_heights(mesh,xy[inside]);top[inside]=np.fmax(top[inside],h)
            if is_glass:
                glass[inside]=np.fmax(glass[inside],h)
    scores={}
    for id_ in list(np.unique(ids))+['eligible']:
        test=(eligible if id_=='eligible' else ids==id_) & np.isfinite(truth+top)
        err=np.abs(truth[test]-top[test])
        scores[str(id_)]=dict(pairs=len(err),mean_abs_m=float(err.mean()),median_abs_m=float(np.median(err)),
                              glass_visible=int(np.sum(np.abs(top[test]-glass[test])<.01)))
    report[folder.name]=scores
profile=folders[-1]
structure=next((p for i,p,t in features if i==1011972754),None)
if structure is not None:
    c=np.array(structure.centroid.coords[0]);camera=c+np.array([10.,-8.])
    tile=next(t for t in grid.tiles() if t.bounds[0]<=camera[0]<=t.bounds[2] and t.bounds[1]<=camera[1]<=t.bounds[3])
    surf=TerrainFaces(tile.bounds,np.load(profile/'terrain'/(tile.key+'.npy')))
    origin=np.asarray(meta['assembled_origin_east_up_south_m'])
    def v(pos,y):return ([pos[0],y,pos[1]]-origin).tolist()
    view=[dict(eye=v(camera,surf.height(camera[None,:])[0]+1.65),target=v(c,float(np.nanmedian(truth[ids==1011972754]))-.4))]
    (profile/'cameras.json').write_text(json.dumps(view,indent=2)+'\n')
Path(__file__).with_name('results.json').write_text(json.dumps(report,indent=2)+'\n')
print([(k,v['eligible']) for k,v in report.items()])
