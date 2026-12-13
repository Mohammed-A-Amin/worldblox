from probe import OUT, a, axis, north, origin, scale, PLACE, open_mapping, field, group_bytes, geometry_columns, _native_blob, ET

import numpy as np

def wall_faces(mapping, row):
    blob = _native_blob(ET.fromstring(group_bytes(mapping, 'Geometry', row['key'])))
    faces = (geometry_columns(row, blob)[0].astype(float) + row['center']) * scale + origin
    horizontal = faces[:, :, [0, 2]] - a
    return np.stack((horizontal @ axis, faces[:, :, 1], horizontal @ north), axis=2)

if __name__ == '__main__':
    with open_mapping(PLACE) as mapping:
        for row in field(mapping, 'manifest')[2]['meshes']:
            if 'w24025437' not in row['node'] or not row['node'].endswith(('wall-finish', '_building')):
                continue
            faces = wall_faces(mapping, row)
            lo, hi = faces.min(1), faces.max(1)
            print(row['node'])
            use = (hi[:,0]>7)&(lo[:,0]<24)&(hi[:,1]>101.2)&(lo[:,1]<101.9)&(lo[:,2]>-7)&(hi[:,2]<3)
            for mn, mx in zip(lo[use],hi[use]):
                print(np.round(mn,3),np.round(mx,3))
    for f in OUT.glob('*.npy'):
        p = np.load(f)
        print(f.name)
        for limits in [(7,24,-2.5,0),(7,24,-.30,.10),(7,24,-.5,-.15),(6,25,-2.5,-.15)]:
            l,h,n0,n1 = limits
            q = p[(p[:,0]>=l)&(p[:,0]<=h)&(p[:,1]>=n0)&(p[:,1]<=n1)&(abs(p[:,2]-101.62)<=.10)]
            print(limits,len(q),np.round(np.quantile(q[:,:3],[0,.03,.5,.97,1],axis=0),3).tolist() if len(q) else [])
