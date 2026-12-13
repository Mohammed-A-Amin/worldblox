from measure import *
from PIL import Image,ImageDraw
cam=Cameras()
scaled=lambda x,y:np.array([x*3.008,y*2000/665])
seed={
"LF":{157:scaled(778,597),188:scaled(376,550),230:scaled(112.5,361.7)},
"LO":{157:scaled(382,623),230:scaled(126,348)},
"LT":{157:scaled(344,508),230:scaled(104,340)},
"RF":{193:scaled(589,518),230:scaled(664,467),232:scaled(528,488)},
"RO":{230:scaled(774,437),316:scaled(493,602)},
"RT":{230:scaled(718,412),316:scaled(413,493)}
}
for name,d in seed.items():
 x=cam.triangulate(d); print(name,'error', {i:np.round(cam.project(i,x)/[3.008,2000/665]-p/[3.008,2000/665],1) for i,p in d.items()})
def image(n):
 for p in [OUT/'full',Path('build/giannini-views/images'),Path('build/giannini-views/images_2'),OUT]:
  path=p/f'frame_{n:05d}.jpeg'
  if path.is_file():return Image.open(path).resize((1000,665))
def pano():
 a=cam.triangulate(seed['LF']); b=cam.triangulate(seed['RF']); c=cam.triangulate(seed['LO'])
 X=b-a;span=np.linalg.norm(X);X/=span
 Y=c-a;Y-=Y@X*X;Y/=np.linalg.norm(Y)
 ny,nx=480,1400
 uu,vv=np.meshgrid(np.arange(nx),np.arange(ny))
 xyz=a+(uu[...,None]-250)*span/890*X+(480-vv[...,None]-95)*span/890*Y
 for f in [157,188,193,230,232,316]:
  im=np.array(image(f))
  uv=(cam.project(f,xyz)/[3.008,2000/665]).astype('float32')
  warped=cv2.remap(im,uv[...,0],uv[...,1],cv2.INTER_LINEAR)
  p=Image.fromarray(warped);dr=ImageDraw.Draw(p)
  for k,d in seed.items():
   q=cam.triangulate(d)-a;u=q@X/span*890+250;v=480-95-q@Y/span*890;dr.ellipse((u-3,v-3,u+3,v+3),fill='red');dr.text((u,v+4),k,fill='red')
  p.save(OUT/f'plan-{f}.jpg')
pano()
