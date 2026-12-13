from probe import *
from collections import Counter
import trimesh
from native_grinnell_crossing import clearance

source=load_place(once(BASE))
old=next(r for r in source[0]['meshes'] if r['node']=='r00_c03_wood_9')
cols=geometry_columns(old,source[2][old['key']])
xyz=(cols[0].astype(float)+old['center'])*source[0]['metersPerStud']+ORIGIN
sl=(xyz[:,:,[0,2]]-start)@np.array([ax,lat]).T
print("wood exact",old, np.unique(np.round(np.c_[sl.reshape(-1,2),xyz[:,:,1].reshape(-1)],4),axis=0), np.unique(cols[-1].reshape(-1,4),axis=0))
local=local_meshes(BASE,middle,14,packed=source)
for s in np.r_[np.arange(-2,3,.25),np.arange(8,11.75,.25)]:
    l=np.array([-.5,0,.5])+(.26509845*s/-1.76424211 if s<0 else -.17303*(s-line.length) if s>line.length else 0)
    q=xy(s,l)
    print('ties',s,'l',np.round(l,2),'floor',np.round(mesh_heights(local['walking'],q),3))
for f in FLIGHTS:
    points=np.load(HERE.parent/'west-creek-bridge-v18'/f'{PID}-{f}.npz')['cloud']
    s,l=((points[:,:2]-start)@np.array([ax,lat]).T).T
    z=points[:,2]
    print(f)
    for b in np.arange(1,9,.5):
        keep=(s>=b)&(s<b+.5)&(abs(z-83.55)<.16)&(abs(l)<1.5)
        if keep.any():
            print(b,int(keep.sum()),np.round(np.quantile(l[keep],[0,.1,.5,.9,1]),2),round(np.median(z[keep]),3))
