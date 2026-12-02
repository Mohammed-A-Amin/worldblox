"""Fit roof vertices from nearby survey returns confined to their mapped building part."""
import json
from pathlib import Path
import sys
import numpy as np
import shapely
import trimesh
from scipy.spatial import cKDTree
from doorway_returns import extract
from magnes_eave import RoofAssembly
from roof_strip_transfer import cells
from package_strip_transfer import package
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE=Path(__file__).parent
IDS=['w669491486','w431328514']
FLIGHTS=['CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018']

def cloud(grid,p,k,name):
    cache=Path('build/li-ka-roof-returns')/(k+'-'+name+'.npz')
    if cache.exists():a=np.load(cache)['points']
    else:a=extract(grid,p,name,point_source_ids=True)
    return a[a[:,3]==a[:,4]]

def run(base,out):
    grid=Grid();features,_,_=load_map(grid,Path('.cache/osm'))
    m=json.loads((base/'manifest.json').read_bytes());origin=np.array(m['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(base/'campus.glb',process=False);raw=RoofAssembly((base/'campus.glb').read_bytes())
    rows=[];cases=[]
    for k in IDS:
        poly=next(p for fid,p,_ in features if fid==k)
        a,b=[cloud(grid,poly,k,f) for f in FLIGHTS]
        tree=cKDTree(a[:,:2]);sites=cells(b[:,:3]);node,=[n for n in scene.graph.nodes_geometry if '_'+k+'_' in n and n.endswith('_building')]
        t,key=scene.graph[node];off=origin+t[:3,3];mesh=scene.geometry[key]
        v=mesh.vertices.copy();up=np.unique(mesh.faces[mesh.face_normals[:,1]>1e-8]);down=np.unique(mesh.faces[mesh.face_normals[:,1]<-1e-8])
        # Include duplicates at UV seams while preserving each underside vertex.
        positions,inverse=np.unique(v,axis=0,return_inverse=True)
        eligible=np.setdiff1d(inverse[up],inverse[down])
        outputs=[positions.copy(),positions.copy()];counts=[0,0]
        for j in eligible:
            xy=(positions[j]+off)[[0,2]];idx=tree.query_ball_point(xy,1.35)
            if len(idx)<8:continue
            sample=a[idx]
            if np.linalg.eigvalsh(np.cov(sample[:,:2].T)).min()<.035:continue
            outputs[0][j,1]=np.median(sample[:,2])-off[1];counts[0]+=1
            strip_levels=[]
            for strip in np.unique(sample[:,5]):
                z=sample[sample[:,5]==strip,2]
                if len(z)>=3:strip_levels.append(np.median(z))
            if len(strip_levels)<2:continue
            median=np.median(strip_levels);agreed=np.abs(np.array(strip_levels)-median)<.3
            if agreed.sum()<2 or agreed.mean()<.66:continue
            level=np.median(np.array(strip_levels)[agreed])
            if np.mean(abs(sample[:,2]-level)<.4)<.55:continue
            outputs[1][j,1]=level-off[1];counts[1]+=1
        row=dict(node=node,roof_vertices=len(eligible),local_updates=counts[0],consensus_updates=counts[1])
        masks={'all':np.ones(len(sites),bool),'high':sites[:,2]>87} if k==IDS[0] else {'all':np.ones(len(sites),bool)}
        def grade(vertices):
            h=mesh_heights(trimesh.Trimesh(vertices,mesh.faces,process=False),sites[:,:2]-off[[0,2]])+off[1]
            return {label:dict(cells=int(np.isfinite(h[mask]).sum()),mae_m=float(np.nanmean(abs(h[mask]-sites[mask,2]))),p90_m=float(np.nanquantile(abs(h[mask]-sites[mask,2]),.9))) for label,mask in masks.items()}
        row['before']=grade(v)
        for label,pos in zip(('local_median','strip_consensus'),outputs):
            row[label]=grade(pos[inverse])
        selected=outputs[1][inverse]
        weld=trimesh.Trimesh(selected.astype('f4'),mesh.faces,process=True)
        if not weld.is_watertight or not weld.is_winding_consistent or min(weld.area_faces)<1e-10:raise ValueError('Unsafe mesh '+node)
        prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives']
        raw._append_vec3(prim,'POSITION',selected)
        row.update(vertices_changed=int(np.sum(abs(v[:,1]-selected[:,1])>.0001)),primary_level_m=float(np.median(a[:,2])))
        rows.append(row);cases.append((node,sites,off))
    out.mkdir();raw.write(out/'campus.glb');sc=trimesh.load_scene(out/'campus.glb',process=False)
    for (node,sites,off),row in zip(cases,rows):
        _,key=sc.graph[node];z=mesh_heights(sc.geometry[key],sites[:,:2]-off[[0,2]])+off[1]
        row['reopened_mae_m']=float(np.nanmean(abs(z-sites[:,2])))
    report=out/'part-grade.json';report.write_text(json.dumps(rows,indent=2));package(base,out,report)
    manifest=json.loads((out/'manifest.json').read_bytes())
    for row in rows:
        fid=row['node'].split('_')[2];piece=next(r for r in manifest['features'] if r['id']==fid)['pieces'][0]
        piece.pop('tested_roof_edge',None)
        piece['surveyed_part_roof']=dict(source=FLIGHTS[0],method='within-part return heights with flight-strip agreement')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    cams=json.loads((base/'cameras.json').read_bytes());(out/'cameras.json').write_text(json.dumps([cams[0]]))
    return rows
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
