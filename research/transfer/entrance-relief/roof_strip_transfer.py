"""Test one footprint-edge selection per building on previously unused roof strips."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Point,Polygon
from magnes_eave import RoofAssembly,extract
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

NAMES=['Wheeler Hall','North Gate Hall','Haviland Hall','Hilgard Hall','Gilman Hall','Hildebrand Hall','Morrison Hall','Mulford Hall','Campbell Hall','International House','The Law Building','ΘΔΧ']

def cells(pts):
    keys=np.floor(pts[:,:2]*2).astype(int)
    _,inv=np.unique(keys,axis=0,return_inverse=True)
    return np.array([np.median(pts[g],axis=0) for g in np.split(np.argsort(inv),np.cumsum(np.bincount(inv))[:-1])])

def run(base,out,expanded=False):
    grid=Grid()
    buildings,_,_=load_map(grid,Path('.cache/osm'))
    manifest=json.loads((base/'manifest.json').read_bytes())
    org=np.array(manifest['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    cases=[];reports=[]
    if expanded:
        pool=[f for f in buildings if f[2].get('name') not in NAMES and f[0]!='w37060579' and f[1].area>=80]
        pool.sort(key=lambda f:f[0])
        chosen=np.random.default_rng(307).choice(len(pool),min(36,len(pool)),replace=False)
        cases_to_screen=[(pool[i][2].get('name',pool[i][0]),[pool[i]]) for i in chosen]
        cases_to_screen.extend((f[2].get('name',f[0]),[f]) for f in buildings if f[2].get('name') in NAMES and f[2].get('roof:shape') in ('dome','pyramidal'))
    else:
        cases_to_screen=[(title,[f for f in buildings if f[2].get('name')==title]) for title in NAMES]
    for title,matches in cases_to_screen:
        row=dict(building=title);reports.append(row)
        if len(matches)!=1:
            row['skip']='ambiguous or missing footprint';continue
        k,p,t=matches[0]
        nodes=[n for n in scene.graph.nodes_geometry if '_'+k+'_' in n and n.endswith('_building')]
        if len(nodes)!=1 or p.geom_type!='Polygon':
            row['skip']='no single shell';continue
        points=np.array(p.exterior.coords);i=np.linalg.norm(np.diff(points,axis=0),axis=1).argmax()
        a,b=points[i:i+2];length=np.linalg.norm(b-a);axis=(b-a)/length;normal=np.array([axis[1],-axis[0]])
        if p.contains(Point((a+b)/2+.05*normal)):normal=-normal
        strip=p.intersection(grid.polygon).intersection(Polygon([a,b,b-8*normal,a-8*normal]))
        if length<10 or strip.area<20:
            row['skip']='short or clipped edge';continue
        row.update(node=nodes[0],roof_shape=t.get('roof:shape'),length_m=length)
        cases.append((row,strip,a,b,axis,normal))
    area=shapely.union_all([r[1] for r in cases]);shapely.prepare(area)
    clouds=[]
    for src in ['CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018']:
        pts=extract(grid,area,src)
        clouds.append(pts[pts[:,3]==pts[:,4],:3])
    raw=RoofAssembly((base/'campus.glb').read_bytes());grades=[];cams=[]
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    for row,strip,a,b,axis,normal in cases:
        primary,hold=[v[shapely.contains_xy(strip,*v[:,:2].T)] for v in clouds]
        if min(len(primary),len(hold))<20:
            row['skip']='sparse survey';continue
        z=primary[:,2];bins=np.floor(z/.15).astype(int)
        level=float(np.median(z[bins==np.bincount(bins).argmax()]))
        agree=primary[abs(z-level)<.25]
        tree=cKDTree(agree[:,:2]);all_tree=cKDTree(primary[:,:2])
        node=row['node'];t,k=scene.graph[node];off=org+t[:3,3];mesh=scene.geometry[k]
        v=mesh.vertices.copy();xy=(v+off)[:,[0,2]];y=v[:,1]+off[1]
        ss=(xy-a)@axis;dd=-(xy-a)@normal
        support=(y>level-.5)&(ss>=-.02)&(ss<=row['length_m']+.02)&(dd>=-.04)&(dd<8)
        plain=v.copy();protected=v.copy()
        for j in np.flatnonzero(support):
            ids=tree.query_ball_point(xy[j],1.15)
            if len(ids)<8:continue
            around=agree[ids]
            if np.linalg.eigvalsh(np.cov(around[:,:2].T)).min()<.035:continue
            w=np.clip((8-dd[j])/2,0,1)
            dz=w*(np.median(around[:,2])-y[j]);plain[j,1]+=dz
            if (row['roof_shape'] in (None,'flat') and len(ids)>=.72*len(all_tree.query_ball_point(xy[j],1.15))
                    and abs(dz)>.05):
                protected[j,1]+=dz
        sites=cells(hold)
        def heights(vertices):
            candidate=trimesh.Trimesh(vertices,mesh.faces,process=False)
            return mesh_heights(candidate,sites[:,:2]-off[[0,2]])+off[1]
        before=heights(v);naive=heights(plain);guard=heights(protected)
        ok=np.isfinite(np.c_[before,naive,guard]).all(1)
        row.update(cells=int(ok.sum()),primary_level_m=level,vertices_changed=int(np.sum(protected[:,1]!=v[:,1])))
        for name,h in [('base',before),('naive',naive),('guarded',guard)]:
            row[name+'_mae_m']=float(np.mean(abs(h[ok]-sites[ok,2])))
        if row['vertices_changed']:
            prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives']
            assert 'NORMAL' not in prim['attributes']
            raw._append_vec3(prim,'POSITION',protected)
            grades.append((row,sites,off,ok))
            target=(a+b)/2
            eye=target+normal*min(32,max(14,row['length_m']*.45))
            cams.append((row['building'],dict(eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-org).tolist(),target=([target[0],level,target[1]]-org).tolist())))
    out.mkdir();raw.write(out/'campus.glb')
    final=trimesh.load_scene(out/'campus.glb',process=False)
    for row,sites,off,ok in grades:
        _,k=final.graph[row['node']]
        h=mesh_heights(final.geometry[k],sites[:,:2]-off[[0,2]])+off[1]
        row['reopened_mae_m']=float(np.mean(abs(h[ok]-sites[ok,2])))
    (out/'camera-index.json').write_text(json.dumps(dict(cams),indent=2))
    return reports

if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:3]),expanded='--expanded' in sys.argv[3:]),indent=2))
