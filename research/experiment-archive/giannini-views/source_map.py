from pathlib import Path
import json,sys,numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates,median_filter
from PIL import Image,ImageDraw
import pycolmap
P=Path('build/giannini-views');HERE=Path('research/berkeley/giannini-views')
reg=json.loads((HERE/'construction.json').read_text());r=pycolmap.Reconstruction(P/'colmap/sparse/0')
points=[p for p in r.points3D.values() if p.track.length()>=3 and p.error<=1.5]
xyz=np.array([p.xyz for p in points]);colors=np.array([p.color for p in points])
wb=np.array(reg['world_axes']);lb=np.array(reg['local_axes']);scale=reg['metric_scale']
def forward(xyz):return (xyz-reg['point_origin'])@lb.T*scale@wb+reg['world_origin']
def backward(w):return (w-reg['world_origin'])@wb.T/scale@lb+reg['point_origin']
world=forward(xyz);use=(world[:,0]>400)&(world[:,0]<470)&(world[:,2]>195)&(world[:,2]<270)&(world[:,1]>76)&(world[:,1]<88)
world=world[use];colors=colors[use];tree=cKDTree(world[:,[0,2]])
res=.075;left=405;top=203;W=800;H=800
zz,xx=np.mgrid[:H,:W];xz=np.stack([left+(xx+.5)*res,top+(zz+.5)*res],axis=2).reshape(-1,2)
dist,index=tree.query(xz,k=12)
floor=np.percentile(world[index,1],25,axis=1); wxyz=np.column_stack((xz[:,0],floor,xz[:,1]));q=backward(wxyz)
color=colors[index[:,0]].copy();color[dist[:,0]>.6]=235;Image.fromarray(color.reshape(H,W,3)).save(P/'geo-cloud.jpg')
# Estimate the actual walkable height from the local near-ground sparse observations. Render
# with steepest available camera incidence; reject pixels without nearby sparse support.
best=np.full(len(xz),-np.inf);out=np.full((len(xz),3),235,np.uint8)
for f in sorted((P/'images_2').glob('*.jpeg'))+sorted((P/'images').glob('*.jpeg')):
 im=r.find_image_with_name(f.name);cam=r.cameras[im.camera_id];mat=im.cam_from_world().matrix()
 rays=q@mat[:,:3].T+mat[:,3];xy=cam.img_from_cam(rays); center=forward(im.projection_center());delta=wxyz-center;distance=np.linalg.norm(delta,axis=1)
 score=-delta[:,1]/distance
 ok=(rays[:,2]>0)&(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<cam.width-1)&(xy[:,1]<cam.height-1)&(dist[:,1]<.7)&(score>.13)&(score>best)
 if ok.any():
  imarr=np.asarray(Image.open(f));j=(xy[ok]*[imarr.shape[1]/cam.width,imarr.shape[0]/cam.height]).astype(int);out[ok]=imarr[j[:,1],j[:,0]];best[ok]=score[ok]
Image.fromarray(out.reshape(H,W,3)).save(P/'geo-source.jpg')
np.savez_compressed(P/'map.xyz.npz',world=world,xyz=xyz[use],height=floor.reshape(H,W))
