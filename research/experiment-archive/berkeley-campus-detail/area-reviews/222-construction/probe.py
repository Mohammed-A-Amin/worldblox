from pathlib import Path
import json
import numpy as np
import trimesh
from benchmark_native import load_place, once, geometry_columns
from worldblox.experiment import mesh_heights

HERE=Path(__file__).resolve().parent
DETAIL=HERE.parents[1]
BASE=DETAIL/'ground-photo-campus-v21-verified'
CONTROL=BASE/'Rebuilt/geometry/manifest.json'
ORIGIN=np.array(json.loads(CONTROL.read_text())['assembled_origin_east_up_south_m'])
HOST='r01_c05_r6411209_0_0_0_building-wall-finish'
DOOR='facade-r6411209-0-59-1-0'

def mesh(triangles):
    return trimesh.Trimesh(triangles.reshape(-1,3),np.arange(triangles.size//3).reshape(-1,3),process=False)

def world(row, packed):
    return (geometry_columns(row,packed[2][row['key']])[0]+row['center'])*packed[0]['metersPerStud']+ORIGIN

def controls(packed):
    door=next(m for m in packed[1]['modules'] if m['id']==DOOR)
    pos=np.array(door['xyz'])+ORIGIN
    # A viewer facing the entrance sees the facade's direction run to the right.
    right=np.array(door['along'])
    outward=np.array([right[1],-right[0]])
    return pos,right,outward

def section(tris,pos,right,outward):
    flat=tris[:,:,[0,2]]-pos[[0,2]]
    return np.stack((flat@right,flat@outward,tris[:,:,1]-pos[1]),axis=-1)

def main():
    packed=load_place(once(BASE))
    pos,a,b=controls(packed)
    src=next(row for row in packed[0]['meshes'] if row['node']==HOST)
    t=section(world(src,packed),pos,a,b)
    print('door',pos,a,b)
    print('wall right/depth')
    for h in [0,.15,.6,1.2,2.0,3.0]:
        s=np.r_[-4.8,-4.65,-4.55,-4.5,-4.35,-4.3,-4.2,-4.1,0.]
        print(h,list(zip(s,np.round(mesh_heights(mesh(t),np.c_[s,np.full(len(s),h)]),3))))
    print('near edges',np.unique(np.round(t.reshape(-1,3)[(abs(t.reshape(-1,3)[:,0])<6)&(abs(t.reshape(-1,3)[:,1])<2)&(abs(t.reshape(-1,3)[:,2])<5)],3),axis=0)[:90])
    print('ground')
    keep=[]
    for row in packed[0]['meshes']:
        if not row.get('walkable') or not row['node'].startswith('r01_c05_'):continue
        w=world(row,packed)
        w=w[(np.linalg.norm(w[:,:,[0,2]].mean(1)-pos[[0,2]],axis=-1)<14)&(w[:,:,1].mean(1)<pos[1]+2)]
        if len(w):keep.append(w)
    t=np.concatenate([section(w,pos,a,b) for w in keep])[:,:,[0,2,1]]
    s=np.r_[-4.8,-4.65,-4.55,-4.5,-4.35,-4.3,-4.2,-4.1,0.]
    for d in [.0,.1,.3,.5,1]:
        print(d,np.round(mesh_heights(mesh(t),np.c_[s,np.full(len(s),d)]),3))
    cutter=np.load(DETAIL/'area-reviews/06/evans-cutter.npz')
    c=mesh(cutter['vertices'][cutter['faces']])
    for s in [-4.6,-4.35,-4.25,-4.1,-4.0]:
        print('cutter',s,c.contains([pos+np.array([*(a*s+b*d)[:1],h,(a*s+b*d)[1]]) for h,d in [(1,0),(1,.15),(1,-.15)]]))
if __name__=='__main__':main()
