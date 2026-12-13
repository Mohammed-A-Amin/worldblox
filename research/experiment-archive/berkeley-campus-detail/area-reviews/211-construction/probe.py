from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from benchmark_native import once, geometry_columns, virtual_blobs, read
from merge_checked_native import open_mapping, field, group_bytes
from worldblox.grid import Grid

OUT=Path(__file__).resolve().parent
V20=OUT.parents[1]/'ground-photo-campus-v20-verified'
BASE=once(V20)
SCENE=read(V20/'Rebuilt/geometry/manifest.json')
ORIGIN=np.array(SCENE['assembled_origin_east_up_south_m'])
GRID=Grid(SCENE['bounds_wsen'])
START, END=np.array(GRID.project([-122.2589288,-122.2588155],[37.8719529,37.8719773])).T
LENGTH=float(np.linalg.norm(END-START))
AXIS=(END-START)/LENGTH
FRAME=np.array([AXIS,[-AXIS[1],AXIS[0]]])
TILE='r02_c04'

def load_columns(source,row):
    key=row['key']
    blob=virtual_blobs(ET.fromstring(b'<root>'+group_bytes(source,'Geometry',key)+b'</root>'))[key]
    cols=geometry_columns(row,blob)
    cols[0]=(cols[0].astype(float)+row['center'])*.28+ORIGIN
    return cols

def local(xyz):
    return (xyz[...,[0,2]]-START)@FRAME.T

if __name__=='__main__':
    print(START,END,LENGTH)
    tile=f'r{int(START[1]//GRID.tile_size):02d}_c{int(START[0]//GRID.tile_size):02d}'
    print(tile)
    with open_mapping(BASE) as src:
        for row in field(src,'manifest')[2]['meshes']:
            if not row['node'].startswith(('r02_c04','r02_c05')) or not any(x in row['node'] for x in ['ground','concrete','pavers','brick','asphalt','grass','collision']): continue
            x,y,z=np.array(row['center'])*.28+ORIGIN
            if max(abs(x-START[0]),abs(z-START[1]))>150: continue
            cols=load_columns(src,row)
            coords=local(cols[0])
            inside=((coords.max(1)>[-.1,-.9])&(coords.min(1)<[LENGTH+.1,.9])).all(1)
            if inside.any():
                q=cols[0][inside]
                print(row['node'],row['key'],row['walkable'],int(inside.sum()),np.round(np.unique(q[:,:,1])[:40],3),np.round(coords[inside].reshape(-1,2).min(0),3),np.round(coords[inside].reshape(-1,2).max(0),3))
    from worldblox.experiment import mesh_heights
    import trimesh
    def mesh(tris):
        return trimesh.Trimesh(vertices=tris.reshape(-1,3),faces=np.arange(tris.size//3).reshape(-1,3),process=False)
    with open_mapping(BASE) as src:
        rows={row['key']:row for row in field(src,'manifest')[2]['meshes']}
        for label,keys in [('tread',['mesh_02702','mesh_02846']),('ground',['mesh_02753','mesh_02908','mesh_02909'])]:
            tris=np.concatenate([load_columns(src,rows[key])[0] for key in keys])
            loc=local(tris)
            mask=((loc.max(1)>[-.01,-.86])&(loc.min(1)<[LENGTH+.01,.86])).all(1)
            if label=='tread':
                q=loc[mask]
                z=tris[mask,:,1]
                h=(np.ptp(z,axis=1)<.0002)&(abs(np.linalg.det(q[:,1:]-q[:,:1]))>1e-4)
                print('flat interval bounds:',np.unique(np.round(np.c_[q[h,:,0].min(1),q[h,:,0].max(1),z[h].mean(1)],5),axis=0))
            s=np.linspace(.02,LENGTH-.02,40)
            print(label,np.round(mesh_heights(mesh(tris[mask]),np.c_[s,np.zeros(len(s))]@FRAME+START),3))
