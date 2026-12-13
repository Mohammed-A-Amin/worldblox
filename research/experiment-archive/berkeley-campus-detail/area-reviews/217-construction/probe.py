from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from merge_checked_native import field, group_bytes, open_mapping
from benchmark_native import geometry_columns, once, virtual_blobs

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
RELEASE = OUT.parents[1] / 'ground-photo-campus-v21-verified'
BASE = once(RELEASE)
CONTROL = json.loads((RELEASE/'Rebuilt/geometry/manifest.json').read_text())
ORIGIN = np.array(CONTROL['assembled_origin_east_up_south_m'])
EDGE_ID = 'w1410826203-e0004'
EDGE = json.loads((ROOT/'build/wall-observability/edges.json').read_text())['features'][EDGE_ID]
START, AXIS, NORMAL = (np.asarray(EDGE[x]) for x in ('start','axis','outward'))

def decode(mapping, row, scale):
    xml = group_bytes(mapping, 'Geometry', row['key'])
    blob = virtual_blobs(ET.fromstring(b'<root>'+xml+b'</root>'))[row['key']]
    columns = geometry_columns(row, blob)
    return (columns[0].astype(float)+row['center'])*scale+ORIGIN, columns[-1]

def local(points):
    relative = points[..., [0, 2]] - START
    return np.stack((relative @ AXIS, points[..., 1], relative @ NORMAL), axis=-1)

def survey(name):
    with np.load(ROOT / f'build/wall-observability/{name}_lidar.npz') as data:
        return data[EDGE_ID][:, :3]

if __name__ == '__main__':
    for name in ('primary','evaluation_only'):
        cloud = survey(name)
        print(name, len(cloud))
        for low in np.arange(100,108.5,.25):
            samples=cloud[(cloud[:,0]>2)&(cloud[:,0]<30)&(cloud[:,2]>=low)&
                          (cloud[:,2]<low+.25)&(abs(cloud[:,1])<1.3)]
            if len(samples)>5:
                print(low,len(samples),np.quantile(samples[:,1],[.25,.5,.75]).round(2))
    with open_mapping(BASE) as p:
        metadata = field(p,'manifest')[2]
        row, = [r for r in metadata['meshes'] if r['node'].endswith('r7981332_0_0_0_building-wall-finish')]
        xyz, color = decode(p,row,metadata['metersPerStud'])
        q=local(xyz)
        mask=(abs(q[:,:,2])<.001).all(1)&(q[:,:,0].min(1)>-.001)&(q[:,:,0].max(1)<32.258)
        for c in np.unique(color[mask,0],axis=0):
            g=q[mask & (color[:,0]==c).all(1)].reshape(-1,3)
            print(c,len(g),g.min(0).round(3),g.max(0).round(3))
