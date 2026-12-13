from probe import *
from worldblox.experiment import mesh_heights
import trimesh

def scene_triangles(mapping,row):
    return (geometry(mapping,row)[0].astype(float)+row['center'])*.28

def mesh(tri):
    return trimesh.Trimesh(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3),process=False)

def ground_near(mapping,meta,anchor):
    tris=[]
    for row in meta['meshes']:
        if not row.get('walkable') or not row['node'].startswith('r00_c07_'):
            continue
        tri=scene_triangles(mapping,row)
        delta=tri[:,:,[0,2]]-anchor[[0,2]]
        keep=(delta.min(axis=1)<4).all(axis=1)&(delta.max(axis=1)>-4).all(axis=1)
        if keep.any():
            print('near floor',row['node'],keep.sum())
            tris.extend(tri[keep])
    return mesh(np.asarray(tris))

def inspect(mapping):
    meta=field(mapping,'manifest')[2]
    host=scene_triangles(mapping,next(r for r in meta['meshes'] if r['key']=='mesh_01481'))
    rows=index_layout(layout(mapping))
    local=[r for _,r in rows.values() if r['wall']=='w473599694-0-25']
    print('recipes',local)
    along=np.asarray(local[0]['along'])
    out=np.array([along[1],-along[0]])
    anchor=np.asarray(local[0]['xyz'])
    localtri=np.stack(((host[:,:,[0,2]]-anchor[[0,2]])@along,host[:,:,1],(host[:,:,[0,2]]-anchor[[0,2]])@out),axis=2)
    onplane=np.max(abs(localtri[:,:,2]+.056),axis=1)<.002
    onplane &= (localtri[:,:,0].min(axis=1)>-9)&(localtri[:,:,0].max(axis=1)<9)
    p=localtri[onplane]
    print('plane totals',p.min(axis=(0,1)),p.max(axis=(0,1)),len(p))
    print('plane station extents',np.unique(np.round(p[:,:,0],4)))
    print('plane height extents',np.unique(np.round(p[:,:,1],4)))
    floor=ground_near(mapping,meta,anchor)
    for depth in (.01,.15,.5,1.):
        stations=np.linspace(p[:,:,0].min()+.04,p[:,:,0].max()-.04,11)
        sample=anchor[[0,2]]+stations[:,None]*along+depth*out
        print('floor',depth,stations,mesh_heights(floor,sample))
    return meta,host,local,along,out,anchor,p,floor
if __name__=='__main__':
    with open_mapping(b) as m: inspect(m)
