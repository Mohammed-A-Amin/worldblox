from refine import *
hi=cam.triangulate({230:scaled(585,358),316:scaled(226,433),238:scaled(495,429)})
k=json.loads((HERE/'labels.json').read_bytes())
ld={n:cam.triangulate({int(i):v for i,v in o.items()}) for n,o in k.items()}
ax=ld['low_right_front']-ld['low_left_front']; length=np.linalg.norm(ax);ax/=length
nor=np.cross(ax,ld['low_left_outer']-ld['low_left_front']);nor/=np.linalg.norm(nor)
ay=np.cross(nor,ax)
base=ld['low_left_front']+((hi-ld['low_left_front'])@nor)*nor
ny,nx=560,1240
ui,vi=np.meshgrid(np.arange(nx),np.arange(ny)); XYZ=base+(ui[...,None]-230)*length/800*ax+(550-vi[...,None])*length/800*ay
for g in [157,188,230,238,316]:
 im=np.array(full(g));uv=cam.project(g,XYZ).astype('float32'); warp=cv2.remap(im,uv[...,0],uv[...,1],cv2.INTER_LINEAR)
 p=Image.fromarray(warp);dr=ImageDraw.Draw(p)
 for x in range(20,nx,50):dr.text((x,5),str(x),fill='red')
 for y in range(10,ny,50):dr.text((0,y),str(y),fill='red')
 p.save(OUT/f'upper-plan-{g}.jpg')
