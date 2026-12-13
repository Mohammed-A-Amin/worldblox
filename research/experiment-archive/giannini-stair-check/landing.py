from refine import *
import struct
from shapely import contains_xy
from shapely.geometry import Polygon
# Entry landing between the top concrete nosing and recess threshold on the frontal-right source.
cache=OUT/'points.npz'
if not cache.exists():
 data=(DATA/'points3D.bin').read_bytes()
 pos=8; xyz=[]
 for _ in range(struct.unpack_from('<Q',data)[0]):
  _id,x,y,z,r,g,b,e,n=struct.unpack_from('<Q3d3BdQ',data,pos);pos+=51+n*8
  if n>=3 and e<1.5:xyz.append((x,y,z))
 np.savez(cache,xyz=xyz)
xyz=np.load(cache)['xyz']
lo=json.loads((HERE/'labels.json').read_bytes())
q={k:cam.triangulate({int(i):p for i,p in v.items()}) for k,v in lo.items()}
a=q['low_left_front'];b=q['low_right_front'];X=b-a;length=np.linalg.norm(X);X/=length
N=np.cross(X,q['low_left_outer']-a);N/=np.linalg.norm(N);Y=np.cross(N,X)
# Use tracks from directly inspected polygons on the visible upper landing slab.
pts=[]
for f,poly in [(238,[(200,376),(368,394),(570,409),(573,421),(495,423),(390,414),(256,390)]),(241,[(390,322),(559,329),(761,343),(811,353),(745,357),(641,351),(505,335)])]:
 uv=cam.project(f,xyz)/[3.008,2000/665];m=contains_xy(Polygon(poly),uv[:,0],uv[:,1])&(np.linalg.norm(xyz-a,axis=1)<6)
 h=(xyz[m]-a)@N;pts.extend(h.tolist());print(f,len(h),np.quantile(h,[0,.1,.25,.5,.75,.9,1]))
h=0.324;base=a+h*N;print('level',h)
if __name__=='__main__':
 ui,vi=np.meshgrid(np.arange(1400),np.arange(600)); P=base+(ui[...,None]-235)*length/845*X+(565-vi[...,None])*length/845*Y
 for f in [157,188,193,230,238,316]:
  im=np.array(full(f));uv=cam.project(f,P).astype('float32');warp=cv2.remap(im,uv[...,0],uv[...,1],cv2.INTER_LINEAR)
  p=Image.fromarray(warp);dr=ImageDraw.Draw(p)
  for x in range(20,p.width,50):dr.text((x,5),str(x),fill='red')
  for y in range(10,p.height,50):dr.text((0,y),str(y),fill='red')
  p.save(OUT/f'flat-{f}.jpg')
