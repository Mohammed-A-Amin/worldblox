"""Extend the roof to its repeatedly observed raised perimeter and reopen the exported solid."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import Polygon
from doorway_returns import HERE
from worldblox.experiment import mesh_heights
from worldblox.export import linear_colors,write_json
sys.path.append(str(HERE.parent/'world-feature-inventory'))
from package_hedges import RoofAssembly,append_mesh,digest

def run(base,out):
    root=Path('build/magnes-drive')
    e=np.array(json.loads((HERE/'magnes-registration.json').read_bytes())['east_south_ends'])
    axis=e[1]-e[0];axis/=np.linalg.norm(axis);normal=np.array([axis[1],-axis[0]])
    d=np.load(root/'CA_AlamedaCo_3_2021-wall.npz');s,z,n=d['station'],d['z'],d['depth']
    deck=json.loads((HERE/'magnes-eave.json').read_bytes())['roof_level_m']
    upper=(n>.15)&(n<.85)&(z>deck+.35)&(z<deck+1.4)&(s>=0)&(s<34)
    bins=np.floor(z[upper]/.10).astype(int);peak=(np.bincount(bins).argmax()+.5)*.1
    rows=[]
    for i in range(34):
        pick=upper&(s>=i)&(s<i+1)&(abs(z-peak)<.15)
        if pick.sum()>=5:
            rows.append((i+.5,*np.quantile(n[pick],[.1,.9]),np.median(z[pick])))
    st,inside,outside,height=np.array(rows).T
    slope,intercept=np.polyfit(st,(inside+outside)/2,1)
    width=np.median(outside-inside);top=np.median(height)
    edge0=intercept-width/2;edge1=intercept+width/2
    # The visible top and span are observed. The roof-edge underside is an inferred closure.
    section=Polygon([(-.18,deck-.2),(edge1,deck-.2),(edge1,top),(edge0,top),(edge0,deck),(-.18,deck)])
    mesh=trimesh.creation.extrude_polygon(section,height=34.5)
    offset0,h,along=mesh.vertices.T.copy()
    xy=e[0]+along[:,None]*axis+(offset0+slope*along)[:,None]*normal
    mesh.vertices=np.c_[xy[:,0],h,xy[:,1]]
    if mesh.volume<0:mesh.invert()
    mesh=trimesh.intersections.slice_mesh_plane(mesh,[1,0,0],[0,0,0],cap=True)
    assert mesh.is_watertight and mesh.volume>0
    m=json.loads((base/'manifest.json').read_bytes());row=next(r for r in m['tiles'] if r['id']=='r04_c00')
    org=np.array(m['assembled_origin_east_up_south_m']);off=org+row['translation_in_assembled_m']
    mesh.apply_translation(-off);mesh.visual.vertex_colors=linear_colors(np.array([[145,130,119,255]],dtype='uint8'))[0]
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.png','verification.json'))
    node='r04_c00_magnes_roof_edge'
    for f in ('campus.glb',row['glb']):
        raw=RoofAssembly((base/f).read_bytes());append_mesh(raw,node,mesh,'r04_c00_ground');raw.write(out/f)
    row['sha256']=digest(out/row['glb']);row['meshes']+=1;row['triangles']+=len(mesh.faces)
    m['assembly_sha256']=digest(out/'campus.glb');m['assembly_bytes']=(out/'campus.glb').stat().st_size
    piece=next(f for f in m['features'] if f['id']=='w37060579')['pieces'][0]
    piece['roof_edge'] = dict(mesh=node,source='CA_AlamedaCo_3_2021',width_m=width,top_m=top,
                              estimated=['color','underside closure'])
    write_json(out/'manifest.json',m)
    quality=json.loads((out/'quality.json').read_bytes());quality['mesh_count']+=1;quality['triangles']+=len(mesh.faces);write_json(out/'quality.json',quality)
    older=np.load(root/'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018-wall.npz')
    s,z,n=older['station'],older['z'],older['depth']
    xy=e[0]+s[:,None]*axis+n[:,None]*normal
    # Select upper returns by height and a broad search corridor, independently of the new width.
    use=(xy[:,0]>=0)&(s>0)&(n>0)&(n<1)&(z>deck+.35)&(z<deck+1.4)
    sc=trimesh.load_scene(out/'campus.glb',process=False);_,k=sc.graph[node]
    h=mesh_heights(sc.geometry[k],xy[use]-off[[0,2]])+off[1]
    hit=np.isfinite(h)&(h>deck+.35)
    return dict(stations=len(rows),cap_width_m=width,cap_height_m=top,deck_mode_m=deck,
                evaluation_upper_returns=int(use.sum()),hits_on_cap=int(hit.sum()),
                median_vertical_error_on_hits_m=float(np.median(abs(h[hit]-z[use][hit]))),faces=len(mesh.faces))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
