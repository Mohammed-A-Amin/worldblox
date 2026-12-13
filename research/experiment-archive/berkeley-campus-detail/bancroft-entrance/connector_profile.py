from check_replay import *
from replay import read_frame
origin=np.array(read(OLD/"Rebuilt/geometry/manifest.json")['assembled_origin_east_up_south_m'])
pose=pose_for(read_frame(),origin)
_, old, _=decode(OLD,origin,pose)
p=np.load(HERE/'new-connector-points.npy')
for s in np.arange(29,59,.4):
 samples=p[(abs(p[:,0]-s)<.3)&(abs(p[:,1]-1.1)<.3)&(p[:,3]==p[:,4])&(p[:,2]<96)&(p[:,2]>89),2]
 base=metric(old,np.array([[s,1.1]]),pose,origin)[0]
 print(f"{s:5.2f} {len(samples):2d} {float(np.median(samples)) if len(samples) else np.nan:7.3f} {base:7.3f}",flush=True)
