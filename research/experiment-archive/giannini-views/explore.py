from pathlib import Path
import numpy as np,pycolmap,cv2
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
P=Path('build/giannini-views');r=pycolmap.Reconstruction(P/'colmap/sparse/0');cam=r.cameras[1]
im=r.find_image_with_name('frame_00230.jpeg'); mat=im.cam_from_world().matrix();rot=mat[:,:3];center=im.projection_center()
def normalize(a):return a/np.linalg.norm(a)
def ray(points):
 xy=np.array(points)*[cam.width/1100,cam.height/731]
 return cam.cam_ray_from_img(xy)@rot
def axis(pairs):
 ns=[normalize(np.cross(*ray(pair))) for pair in pairs];return np.linalg.svd(ns)[2][-1]
up=axis([[[249,98],[207,350]],[[852,70],[876,444]],[[528,160],[504,355]],[[734,164],[745,295]]])
if up@(-rot[1])<0:up*=-1
side=axis([[[249,98],[852,70]],[[574,304],[668,310]],[[389,355],[504,367]]]);side=normalize(side-up*(side@up));
if side@rot[0]<0:side*=-1
normal=normalize(np.cross(side,up));
if normal@(-rot[2])<0:normal*=-1
points=r.points3D
loc=np.array([s.xyz for s in points.values()]); colors=np.array([s.color for s in points.values()])
xy=[];q=[]
for s in im.points2D:
 if s.has_point3D():xy.append(s.xy/[cam.width/1100,cam.height/731]);q.append(points[s.point3D_id].xyz)
xy=np.array(xy);q=np.array(q); roi=cv2.pointPolygonTest
bounds=np.array([[251,100],[850,72],[875,444],[205,350]],np.int32)
keep=np.array([roi(bounds,tuple(v),False)>=0 for v in xy])
d=(q[keep]-center)@normal
print('plane spread',np.percentile(d,[2,10,25,50,75,90,98]),'support',len(d))
hist,edges=np.histogram(d,bins=160);best=np.argmax(hist);plane=np.median(d[(d>=edges[best])&(d<=edges[best+1])])
rays=ray([[250,95],[852,69]]); corners=center+(plane/(rays@normal))[:,None]*rays; width=np.diff(corners,axis=0)[0]@side
o=np.mean(corners,axis=0);print('width',width,'depth',plane,'corners',corners,'end height diff',np.diff(corners,axis=0)@up)
basis=np.array([side,up,normal]);local=(loc-o)@basis.T; cpos=(np.array([i.projection_center() for i in r.images.values()])-o)@basis.T
np.savez(P/'explore.npz',local=local,color=colors,basis=basis,origin=o,width=width,cameras=cpos)
def plot(axes,limits,name):
 uv=(local[:,axes]/width);dims=np.array([800,600]);lo,hi=np.array(limits).T;ij=((uv-lo)/(hi-lo)*dims).astype(int);ij[:,1]=dims[1]-1-ij[:,1];k=((ij>=0)&(ij<dims)).all(1)
 arr=np.full((600,800,3),230,np.uint8);haxis=list(set([0,1,2])-set(axes))[0]
 for idx in np.argsort(local[:,haxis])[k[np.argsort(local[:,haxis])]]:
  u,v=ij[idx];arr[v:v+2,u:u+2]=colors[idx]
 Image.fromarray(arr).save(P/name)
plot([0,2],[[-2,2],[-1.3,2.3]],'top.jpg');plot([0,1],[[-1,1],[-1,0.25]],'front.jpg')
