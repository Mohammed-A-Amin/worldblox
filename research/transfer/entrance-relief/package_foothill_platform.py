"""Export measured infill beside the existing surface and grade only the added area."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from grade_projection_transfer import top
from part_roof_heights import FLIGHTS,mesh_heights
from package_pulse_surface import package_plane


def run():
    base=Path('build/campus-coverage-preserving-roofs');out=Path('build/campus-foothill-upper-infill')
    cached=Path('build/foothill-platform-data')
    src=json.loads(Path('research/transfer/entrance-relief/foothill-platform.json').read_bytes())
    new=shapely.from_wkb((cached/'upper.wkb').read_bytes())
    m=json.loads((base/'manifest.json').read_bytes());tile=next(t for t in m['tiles'] if t['id']=='r00_c06')
    off=np.array(m['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
    oldscene=trimesh.load_scene(base/tile['glb'],process=False)
    for n in oldscene.graph.nodes_geometry:
        if 'w24907719-patch-' in n:
            tr,k=oldscene.graph[n];mesh=oldscene.geometry[k]
            tri=mesh.vertices[mesh.faces[mesh.face_normals[:,1]>.35]][:,:,[0,2]]+tr[[0,2],3]+off[[0,2]]
            new=new.difference(shapely.union_all(shapely.polygons(tri)).buffer(.005))
    pieces=[p for p in shapely.get_parts(new) if p.area>=1]
    area=shapely.union_all(pieces)
    name='foothill_upper_infill'
    package_plane(base,out,src,area,'w24907719',name,'upper_surface_infill',.10,[.46,.47,.44,1],simplify_m=0)
    scene=trimesh.load_scene(out/tile['glb'],process=False)
    obs=np.load(cached/(FLIGHTS[1]+'.npz'))['points']
    obs=obs[shapely.contains_xy(area,*obs[:,:2].T)]
    tr,k=scene.graph[tile['id']+'_'+name];surf=scene.geometry[k]
    hits=np.isfinite(mesh_heights(surf,obs[:,:2]-off[[0,2]]-tr[[0,2],3]));obs=obs[hits]
    result=dict(added_area_m2=area.area,additional_triangles=len(surf.faces),held_returns=len(obs))
    for label,test in [('before',oldscene),('after',scene)]:
        h=top(test,obs[:,:2],off)
        result[label]=dict(hits=int((abs(h-obs[:,2])<=.25).sum()),mae=float(np.nanmean(abs(h-obs[:,2]))))
    cams=json.loads(Path('build/campus-projection-holdout/cameras.json').read_bytes())
    cams=[c for c in cams if c['name']=='Foothill Hillside 4']
    # Additional fixed overhead comparison for plan coverage.
    center=np.array([src['origin'][0],src['plane'][2],src['origin'][1]])-off+tile['translation_in_assembled_m']
    cams.append(dict(name='Elevated terrace view',eye=(center+[12,18,17]).tolist(),target=center.tolist()))
    (out/'cameras.json').write_text(json.dumps(cams))
    return result


if __name__=='__main__':print(json.dumps(run(),indent=2))
