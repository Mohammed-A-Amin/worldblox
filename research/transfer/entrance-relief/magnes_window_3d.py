"""Check metric plausibility of the observed window using the recovered four-camera component."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import cv2
import numpy as np
import pycolmap as pc
from worldblox.grid import Grid
with contextlib.redirect_stdout(io.StringIO()):
    from magnes_wall import src,dst,hold,project,quad
m=pc.Reconstruction(Path('build/magnes-drive/sparse/0'))
ims={i.name.split('.')[0]:i for i in m.images.values()}
catalog=json.load(gzip.open('research/berkeley/kartaview-camera-metadata.json.gz'))
gps={}
for row in catalog['rows']:
    r=dict(zip(catalog['columns'],row))
    if r['id'] in ims:gps[r['id']]=np.array(Grid().project(float(r['lng']),float(r['lat'])))
names=sorted(ims)
centers=np.array([ims[k].projection_center() for k in names]);pos=np.array([gps[k] for k in names])
ratios=np.linalg.norm(np.diff(pos,axis=0),axis=1)/np.linalg.norm(np.diff(centers,axis=0),axis=1)
scale=float(np.median(ratios))
ia,ib=[ims[k] for k in ['513464705','513464625']]
cam=m.camera(ia.camera_id); A=ia.cam_from_world();B=ib.cam_from_world()
xyz=cv2.triangulatePoints(A.matrix(),B.matrix(),cam.cam_from_img(src).T,cam.cam_from_img(dst).T).T
xyz=xyz[:,:3]/xyz[:,3,None]
mask=np.linalg.norm(project(src)-dst,axis=1)<=4
rng=np.random.default_rng(32);fit=xyz[mask & ~hold]
best=None
for _ in range(250):
    a,b,c=fit[rng.choice(len(fit),3,replace=False)]
    n=np.cross(b-a,c-a);norm=np.linalg.norm(n)
    if norm<1e-8:continue
    good=abs((fit-a)@(n/norm))*scale<.12
    if best is None or good.sum()>best.sum():best=good
q=fit[best].mean(axis=0);n=np.linalg.svd(fit[best]-q)[2][-1]
direction=np.c_[cam.cam_from_img(quad),np.ones(4)]@A.rotation.matrix()
center=ia.projection_center();corners=center+direction*(((q-center)@n)/(direction@n))[:,None]
edges=np.linalg.norm(np.roll(corners,-1,axis=0)-corners,axis=1)*scale
error=abs((xyz[hold & mask]-q)@n)*scale
print(json.dumps(dict(component_frames=names,gps_scale_ratios=ratios.tolist(),gps_positions=pos.tolist(),
                      fitted_ties=int(best.sum()),ties_in_test_plane_band=int((error<.12).sum()),test_ties=len(error),
                      held_median_plane_distance_m=float(np.median(error)),corners_in_front=bool(((corners-center)@A.rotation.matrix()[2]>0).all()),
                      approximate_opening_edges_m=edges.tolist()),indent=2))
