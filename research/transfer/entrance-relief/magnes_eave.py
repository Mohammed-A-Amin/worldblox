"""Fit a low roof strip where an airborne flight repeatedly observes a common elevation."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from doorway_returns import HERE,extract
sys.path.append(str(HERE.parents[1]/'berkeley/roof-residuals'))
from assembly import RoofAssembly

def fit(base,out):
    m=json.loads((base/'manifest.json').read_bytes());org=np.array(m['assembled_origin_east_up_south_m'])
    grid=Grid(m['bounds_wsen']);b,_,_=load_map(grid,Path('.cache/osm'))
    footprint=next(p for ident,p,_ in b if ident=='w37060579').intersection(grid.polygon)
    e=np.array(json.loads((HERE/'magnes-registration.json').read_bytes())['east_south_ends'])
    axis=e[1]-e[0];axis/=np.linalg.norm(axis);normal=np.array([axis[1],-axis[0]])
    strip=Polygon([e[0],e[1],e[1]-normal*8,e[0]-normal*8]).intersection(footprint)
    surveys=['CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018']
    clouds=[]
    for name in surveys:
        pts=extract(grid,strip,name,classes=(0,1,6))
        clouds.append(pts[pts[:,3]==pts[:,4],:3])
    pts=clouds[0];z=pts[:,2];hist=np.floor(z/.15).astype(int)
    level=np.median(z[hist==np.bincount(hist).argmax()])
    consistent=pts[abs(z-level)<.25];tree=cKDTree(consistent[:,:2])
    name='r04_c00_w37060579_0_0_0_building'
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    t,k=scene.graph[name];off=org+t[:3,3];mesh=scene.geometry[k];v=mesh.vertices.copy()
    xy=(v+off)[:,[0,2]];world_y=v[:,1]+off[1]
    roof=world_y>level-.5
    changed=0
    for i in np.flatnonzero(roof):
        depth=-(xy[i]-e[0])@normal
        if not -.04<=depth<8:continue
        ids=tree.query_ball_point(xy[i],1.15)
        if len(ids)<8:continue
        points=consistent[ids]
        if np.linalg.eigvalsh(np.cov(points[:,:2].T)).min()<.035:continue
        w=np.clip((8-depth)/2,0,1)
        new=np.median(points[:,2])
        v[i,1]+=w*(new-world_y[i]);changed+=1
    row=next(r for r in m['tiles'] if r['id']=='r04_c00')
    out.mkdir()
    for file in ('tiles','terrain'):
        shutil.copytree(base/file,out/file)
    for file in ('place_tiles.luau','scale-28m.glb','quality.json','sources.json'):shutil.copyfile(base/file,out/file)
    for file in (Path('campus.glb'),Path(row['glb'])):
        asm=RoofAssembly((base/file).read_bytes());prim,=asm.tree['meshes'][asm.nodes[name]['mesh']]['primitives']
        asm._append_vec3(prim,'POSITION',v)
        assert 'NORMAL' not in prim['attributes']
        asm.write(out/file)
    m['assembly_sha256']=hashlib.sha256((out/'campus.glb').read_bytes()).hexdigest()
    m['assembly_bytes']=(out/'campus.glb').stat().st_size
    row['sha256']=hashlib.sha256((out/row['glb']).read_bytes()).hexdigest()
    piece=next(f for f in m['features'] if f['id']=='w37060579')['pieces'][0]
    roof_y=v[np.unique(mesh.faces[mesh.face_normals[:,1]>1e-8]),1]+off[1]
    piece.update(min_roof_elevation_m=float(roof_y.min()),max_roof_elevation_m=float(roof_y.max()),
                 surveyed_roof_strip=dict(source=surveys[0],local_mode_m=level,changed_vertex_entries=changed))
    (out/'manifest.json').write_text(json.dumps(m,indent=2))
    # Compare both real meshes against all populated half-metre cells in the old flight.
    check=clouds[1];cell=np.floor(check[:,:2]/.5).astype(int);_,idx=np.unique(cell,axis=0,return_inverse=True)
    sites=np.array([np.median(check[idx==j],axis=0) for j in range(idx.max()+1)])
    grade={}
    for folder in (base,out):
        sc=trimesh.load_scene(folder/'campus.glb',process=False);_,k=sc.graph[name]
        h=mesh_heights(sc.geometry[k],sites[:,:2]-off[[0,2]])+off[1]
        err=abs(h-sites[:,2]);grade[folder.name]=dict(cells=int(np.isfinite(err).sum()),median_m=float(np.nanmedian(err)),mae_m=float(np.nanmean(err)),p90_m=float(np.nanquantile(err,.9)))
    d=e[0]+axis*15
    eye=d+normal*15;h=float(np.median(clouds[0][:,2]))
    camera=dict(eye=([eye[0],60.9,eye[1]]-org).tolist(),target=([d[0],h,d[1]]-org).tolist())
    (out/'cameras.json').write_text(json.dumps([camera]))
    return dict(campus_assemblies=grade,changed_vertex_entries=changed,roof_level_m=level)

if __name__=='__main__':print(json.dumps(fit(*map(Path,sys.argv[1:])),indent=2))
