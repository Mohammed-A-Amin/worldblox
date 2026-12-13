from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
from merge_checked_native import open_mapping, field, group_bytes, layout,index_layout
from benchmark_native import virtual_blobs, geometry_columns

ROOT=Path(__file__).resolve().parents[2]
BASE=next((ROOT/'ground-photo-campus-v14-verified').rglob('*.rbxlx'))
ORIGIN=np.array([-199.1497725, 236.5405723])
EAST=np.array([.9855976879477546,-.1691070593205398])
SOUTH=np.array([-EAST[1], EAST[0]])

def read_triangles(source,row):
    arrays=ET.Element('Geometry')
    arrays.append(ET.fromstring(group_bytes(source,'Geometry',row['key'])))
    return (geometry_columns(row,virtual_blobs(arrays)[row['key']])[0]+row['center'])*.28

def local(points):
    xz=points[..., [0,2]]-ORIGIN
    return np.stack((xz @ EAST,points[...,1],xz @ SOUTH),axis=-1)

def heights(triangles,x,z):
    a,b,c=triangles.transpose((1,0,2))
    ab=b-a
    ac=c-a
    det=ab[:,0]*ac[:,2]-ab[:,2]*ac[:,0]
    mask=np.abs(det)>1e-8
    u=((x-a[:,0])*ac[:,2]-(z-a[:,2])*ac[:,0])/np.where(mask,det,1)
    v=(ab[:,0]*(z-a[:,2])-ab[:,2]*(x-a[:,0]))/np.where(mask,det,1)
    mask &= (u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)
    return (a[:,1]+u*ab[:,1]+v*ac[:,1])[mask]

if __name__=='__main__':
    with open_mapping(BASE) as b:
        m=field(b,'manifest')[2]
        for r in m['meshes']:
            if 'w24025426' in r['node'] and ('wall-finish' in r['node'] or 'mapped_doors' in r['node']):
                t=local(read_triangles(b,r))
                if 'wall-finish' in r['node']:
                    near=t[(np.abs(t[...,0].mean(1))<5)&(np.abs(t[...,2].mean(1))<.5)]
                    vals, counts=np.unique(near[:,:,2].round(2),return_counts=True)
                    print('wall plane',list(zip(vals,counts)))
                    print(np.unique(near.reshape(-1,3).round(3),axis=0)[::max(1,len(near)//24)])
                else:
                    print('door local bounds',t.min((0,1)),t.max((0,1)))
        for _,r in index_layout(layout(b)).values():
            if r.get('wall')!='w24025426-0-38': continue
            print(r['id'],r['kit'],local(np.array(r['xyz'])).round(3),r['widthScale'])
        terrain=np.concatenate([local(read_triangles(b,r)) for r in m['meshes'] if r['node']=='r04_c04_ground'])
        for x in (-3,-2,-1,0,1,2,3):
            print(x,[heights(terrain,x,z).round(3).tolist() for z in (0,.15,.4,.7)])
