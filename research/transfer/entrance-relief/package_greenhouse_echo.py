"""Refit existing roof vertices where local survey cells favor the fitted ridge profile."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from greenhouse_echo_roofs import cells, predict
from part_roof_heights import FLIGHTS, RoofAssembly, package, mesh_heights


def run(base,out):
    manifest=json.loads((base/'manifest.json').read_bytes())
    sc=trimesh.load_scene(base/'campus.glb',process=False)
    raw=RoofAssembly((base/'campus.glb').read_bytes())
    cases=json.loads(Path('research/transfer/entrance-relief/greenhouse-echo-roofs.json').read_bytes())
    rows=[]
    for case in cases:
        node=case['node']
        tr,key=sc.graph[node];off=tr[:3,3]+manifest['assembled_origin_east_up_south_m']
        mesh=sc.geometry[key]
        sample,held=[cells(np.load(Path('build/li-ka-roof-returns')/(case['id']+'-'+f+'-roof.npz'))['points']) for f in FLIGHTS]
        xy=sample[:,:2]-off[[0,2]]
        prior=mesh_heights(mesh,xy)+off[1]
        proposed=predict(case['fit'],sample[:,:2])
        tree=cKDTree(sample[:,:2])
        pos,inv=np.unique(mesh.vertices,axis=0,return_inverse=True)
        top=np.unique(inv[mesh.faces[mesh.face_normals[:,1]>1e-8]])
        bottom=np.unique(inv[mesh.faces[mesh.face_normals[:,1]<-1e-8]])
        updates=0
        for i in np.setdiff1d(top,bottom):
            point=(pos[i]+off)[[0,2]]
            idx=np.array(tree.query_ball_point(point,2.),int)
            idx=idx[np.isfinite(prior[idx])]
            if len(idx)<5:
                continue
            ref=sample[idx,2]
            gain=np.mean(np.minimum(abs(prior[idx]-ref),2)-np.minimum(abs(proposed[idx]-ref),2))
            if gain>.05:
                pos[i,1]=predict(case['fit'],point)-off[1]
                updates+=1
        new=pos[inv]
        test=trimesh.Trimesh(new.astype('f4'),mesh.faces,process=True)
        assert test.is_volume and test.is_winding_consistent and test.area_faces.min()>1e-10
        prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives']
        raw._append_vec3(prim,'POSITION',new)
        rows.append(dict(node=node,vertices_changed=updates,primary_level_m=case['fit']['params'][0]))
    out.mkdir()
    raw.write(out/'campus.glb')
    report=out/'edit.json';report.write_text(json.dumps(rows))
    package(base,out,report)
    updated=json.loads((out/'manifest.json').read_bytes())
    scene=trimesh.load_scene(out/'campus.glb',process=False)
    for case,row in zip(cases,rows):
        feat=next(f for f in updated['features'] if f['id']==case['id'])
        piece=feat['pieces'][0];piece.pop('tested_roof_edge',None)
        piece['ridge_fit']=dict(source=FLIGHTS[0],updated_positions=row['vertices_changed'],profile=case['fit'])
        tr,key=scene.graph[row['node']];off=tr[:3,3]+manifest['assembled_origin_east_up_south_m']
        held=cells(np.load(Path('build/li-ka-roof-returns')/(case['id']+'-'+FLIGHTS[1]+'-roof.npz'))['points'])
        err=abs(mesh_heights(scene.geometry[key],held[:,:2]-off[[0,2]])+off[1]-held[:,2])
        row.update(held=int(np.isfinite(err).sum()),mae_m=float(np.nanmean(err)),median_m=float(np.nanmedian(err)),p90_m=float(np.nanquantile(err,.9)))
    (out/'manifest.json').write_text(json.dumps(updated,indent=2))
    return rows


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
