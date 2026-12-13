from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from merge_checked_native import once, open_mapping, field, group_bytes, layout, index_layout
from benchmark_native import geometry_columns, virtual_blobs

def blob(mapping, row):
    folder = ET.fromstring(b'<r>' + group_bytes(mapping,'Geometry',row['key']) + b'</r>')
    return virtual_blobs(folder)[row['key']]


def columns(mapping, row):
    return geometry_columns(row, blob(mapping, row))

DIST = Path(__file__).resolve().parents[2]
BASE = once(DIST/'ground-photo-campus-v14-verified')
HOST = 'r04_c02_w24025440_0_0_0_building'

if __name__ == '__main__':
    with open_mapping(BASE) as m:
        meta=field(m,'manifest')[2]
        rows={r['node']:r for r in meta['meshes']}
        row=rows['Collision-'+HOST]
        triangles=(columns(m,row)[0]+row['center'])*.28
        edges=set()
        for tri in triangles:
            xy=np.unique(tri[:,[0,2]].round(5),axis=0)
            if len(xy)==2 and xy[:,0].mean()>-344:
                edges.add(tuple(map(tuple,xy)))
        for a,b in sorted(edges,key=lambda p:sum(x[1] for x in p)):
            print(a,b,round(np.linalg.norm(np.subtract(a,b)),2))
        for _,r in index_layout(layout(m)).values():
            if r.get('feature')=='w24025440' and r['xyz'][0]>-340 and (r['id'].startswith('entry') or r['id'].startswith('door')):
                print(r)
        print([(r['node'],r['key']) for r in meta['meshes'] if r.get('tile')=='r04_c02' and ('Terrain' in r['node'] or 'terrain' in r['node'])][:30])
        a=np.array([-324.72698,240.79050]); b=np.array([-320.12536,268.57230])
        axis=(b-a)/np.linalg.norm(b-a)
        normal=np.array([axis[1],-axis[0]])
        for row in [rows[HOST+'-wall-finish']]:
            v=(columns(m,row)[0]+row['center'])*.28
            s=(v[:,:,[0,2]]-a)@axis; n=(v[:,:,[0,2]]-a)@normal
            keep=np.all((s>-.02)&(s<28.2)&(abs(n)<.12),axis=1)
            print('wall strips',keep.sum(),np.percentile(v[keep,:,1],[0,25,50,75,100]))
        points=np.array([a+axis*s+normal*d for s in [3,8,14,20,25] for d in [0,.5,1,3]])
        for row in [r for r in meta['meshes'] if '_ground' in r['node'] and np.linalg.norm(np.array(r['center'])[[0,2]]*.28-a)<160]:
            v=(columns(m,row)[0]+row['center'])*.28
            projected=v[:,:,[0,2]]
            edges=projected[:,1:]-projected[:,:1]
            det=edges[:,0,0]*edges[:,1,1]-edges[:,0,1]*edges[:,1,0]
            mask=np.abs(det)>1e-8
            for i,p in enumerate(points):
                d=p-projected[mask,0]
                e,f=edges[mask].transpose(1,0,2)
                u=(d[:,0]*f[:,1]-d[:,1]*f[:,0])/det[mask]
                t=(e[:,0]*d[:,1]-e[:,1]*d[:,0])/det[mask]
                ok=(u>=-1e-5)&(t>=-1e-5)&(u+t<=1+1e-5)
                if ok.any():
                    print('ground',i,np.round(p,3),(v[mask,0,1]+u*(v[mask,1,1]-v[mask,0,1])+t*(v[mask,2,1]-v[mask,0,1]))[ok])
