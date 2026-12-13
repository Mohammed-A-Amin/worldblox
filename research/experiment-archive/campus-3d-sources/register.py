import cv2, numpy as np, json
from scipy import ndimage
from pathlib import Path
cv2.setNumThreads(1)
d=Path(__file__).resolve().parent
def filled(ar):
 m=~np.isfinite(ar)
 return ar[tuple(ndimage.distance_transform_edt(m,return_distances=False,return_indices=True))]
def sharpen(ar):
 ar=filled(ar)
 return np.clip(ndimage.gaussian_filter(ar,2)-ndimage.gaussian_filter(ar,20),-12,12).astype('f')
s=np.load(d/'survey.npz')['surface']
target=sharpen(s); new=target[2::4,2::4]
c5=np.load(d/'c5.npy'); ys,xs=np.where(np.isfinite(c5)); cx,cy=round(np.mean(xs)),round(np.mean(ys))
model=sharpen(c5); csz=28; ioff=2
# Centre and axes of kernel are defined in pixel centres, not grid corners.
offs=np.arange(-csz,csz+1)*4
x,y=np.meshgrid(offs,offs)
def matrix(a,flip):
 a=np.radians(a);r=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
 return r@np.diag([(-1 if flip else 1),1])
def template(angle,flip,scale=1):
 inv=matrix(angle,flip).T/scale
 return cv2.remap(model,(cx+inv[0,0]*x+inv[0,1]*y).astype('f'),(cy+inv[1,0]*x+inv[1,1]*y).astype('f'),cv2.INTER_LINEAR)
scores=[]
for flip in (False,True):
 for a in range(-180,180,2):
  tmp=template(a,flip); loc=cv2.matchTemplate(new,tmp,cv2.TM_CCOEFF_NORMED)
  _,v,_,p=cv2.minMaxLoc(loc);scores.append((v,a,flip,(p[0]+csz)*4+ioff,(p[1]+csz)*4+ioff))
scores.sort(reverse=True); print('COARSE',scores[:7],flush=True)
refined=[]
for _,a,flip,px,py in scores[:3]:
 for da in np.arange(a-1.5,a+1.6,.25):
  for scale in [.995,1.,1.005]:
   tmp=template(da,flip,scale)
   for dy in range(-3,4):
    for dx in range(-3,4):
     patch=target[py+dy-csz*4:py+dy+csz*4+1:4,px+dx-csz*4:px+dx+csz*4+1:4]
     score=cv2.matchTemplate(patch,tmp,cv2.TM_CCOEFF_NORMED).item()
     refined.append((score,da,flip,px+dx,py+dy,scale))
v,a,flip,tx,ty,scale=max(refined)
A=matrix(a,flip)*scale
# convert source absolute x/y coordinate centres to world metric east/south.
origin=np.array([1199.5+cx,4299.5+cy]); fit=np.array([tx+.5,ty+.5]); tr=fit-A@origin
print('winner',v,a,flip,tx,ty,scale,'origin',origin.tolist(),fit.tolist(),'transform',A,tr,flush=True)
def corr(a,b):
 return float(np.corrcoef(a,b)[0,1])
info={'fit':{'model_tile':'c5','native_reference_xy':origin.tolist(),'east_south_reference_m':fit.tolist(),'matrix':A.tolist(),'translation_m':tr.tolist(),'pearson':v,'angle_grid_degrees':float(a),'fixed_scale_selected':scale,'kernel_width_m':csz*8+1,'next_unrelated_coarse_candidate':next([v,a,b,tx,ty] for v,a,b,tx,ty in scores if abs(a-max(refined)[1])>6 or b!=flip)},'tests':{}}
for key in ['c3','c4','c5','c6','c7','c8']:
 m=np.load(d/(key+'.npy')); mask=np.isfinite(m)
 yd,xd=np.where(mask[2::4,2::4]);yd=yd*4+2;xd=xd*4+2
 pos=A@np.vstack([xd+1199.5,yd+4299.5])+tr[:,None]; ok=(pos[0]>1)&(pos[0]<s.shape[1]-1)&(pos[1]>1)&(pos[1]<s.shape[0]-1)
 yi=yd[ok]; xi=xd[ok]; pos=pos[:,ok]-.5
 if not len(xi):continue
 zz=ndimage.map_coordinates(filled(s),[pos[1],pos[0]],order=1)
 n=sharpen(m)[yi,xi]; t=ndimage.map_coordinates(target,[pos[1],pos[0]],order=1); old=m[yi,xi]
 # localized phase agreement: choose no new transform for held-out tiles.
 shift_scores=[]
 for dz in range(-12,13,2):
  for dx in range(-12,13,2):
   shifted=ndimage.map_coordinates(target,[pos[1]+dz,pos[0]+dx],order=1,mode='nearest')
   shift_scores.append((corr(n,shifted),dx,dz))
 info['tests'][key]={'sampled_4m_sites_in_grid':len(yi),'all_projected_sites_in_source':len(xd),'shape_highpass_pearson':corr(n,t),'nearby_peak_dx_dz_supplementary':list(max(shift_scores)),'median_newer_minus_old_z':float(np.median(zz-old)),'median_abs_newer_minus_old_z':float(np.median(abs(zz-old))),'p90_abs_newer_minus_old_z':float(np.quantile(abs(zz-old),.9))}
print(info,flush=True)
(d/'registration.json').write_text(json.dumps(info,indent=2))
