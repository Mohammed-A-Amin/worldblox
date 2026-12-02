"""Check packed terrain and seating together within and beyond reconstructed sectors."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from shapely import contains_xy,union_all
from shapely.geometry import box,shape

from returns_fit import extract
from worldblox.campus_building_grade import _world_mesh,feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def run(base,trial,sectors,survey):
    m=json.loads((trial/'manifest.json').read_bytes())
    grid=Grid(m['bounds_wsen']);bs,_,_=load_map(grid,Path('.cache/osm'))
    origin=m['assembled_origin_east_up_south_m']
    scenes=[trimesh.load_scene(p/'campus.glb',process=False) for p in [base,trial]]
    owners=feature_nodes(scenes[1],m['features'],None);out={}
    for fid,poly,_ in bs:
        parts=[shape(r['polygon']) for r in sectors if r['feature']==fid]
        if not parts:continue
        region=union_all(parts);domain=poly.buffer(5)
        raw=extract(grid,domain,survey,classes=(0,1,2,6,8))
        raw=raw[raw[:,3]==raw[:,4]];xy=raw[:,:2]
        inside=contains_xy(poly,*xy.T);seat=mesh_heights(_world_mesh(scenes[1],[n for n in owners[fid] if n.endswith('_building')],origin),xy)
        sectors_mask=contains_xy(region,*xy.T)
        surfaces=[];grounds=[]
        for scene in scenes:
            ground=np.full(len(xy),np.nan)
            for tile in m['tiles']:
                if not box(*tile['bounds_east_south_m']).intersects(domain):continue
                mesh=_world_mesh(scene,[tile['id']+'_ground'],origin)
                ground=np.fmax(ground,mesh_heights(mesh,xy))
            grounds.append(ground);surfaces.append(np.fmax(ground,seat))
        rows={}
        for name,mask in [('sectors',sectors_mask),('other_venue',inside & ~sectors_mask),('exterior_5m',~inside)]:
            mask=mask&np.isfinite(surfaces[0])&np.isfinite(surfaces[1])
            errors=[abs(h[mask]-raw[mask,2]) for h in surfaces]
            change=abs(grounds[1][mask]-grounds[0][mask]);delta=np.abs(surfaces[1][mask]-surfaces[0][mask])
            rows[name]=dict(points=int(mask.sum()),before_mae_m=float(errors[0].mean()),after_mae_m=float(errors[1].mean()),
                altered_ground=int((change>.001).sum()),changed_top=int((delta>.001).sum()),maximum_top_change_m=float(delta.max()))
        out[fid]=rows
    return out


if __name__=='__main__':
    base,trial,sectors,report,survey=sys.argv[1:]
    Path(report).write_text(json.dumps(run(Path(base),Path(trial),json.loads(Path(sectors).read_bytes()),survey),indent=2)+'\n')
