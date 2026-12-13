import numpy as np,cv2
from scipy.ndimage import gaussian_filter1d, binary_closing, binary_opening, label
from scipy.signal import find_peaks
im=cv2.imread('build/measured-elevations/native-000.png',0);im=cv2.resize(im,(1300,round(1300*im.shape[0]/im.shape[1])),interpolation=cv2.INTER_AREA);x0,y0,x1,y1=110,310,1162,593
H=320; scale=H/(y1-y0);img=cv2.resize(im[y0:y1+1,x0:x1],(round((x1-x0)*scale),H)); ink=img<205
# Remove long horizontal scanning/architecture lines.
horiz=cv2.morphologyEx(ink.astype('uint8'),cv2.MORPH_OPEN,np.ones((1,round(H*.30)),np.uint8)); residual=ink & ~horiz.astype(bool)
sel=residual[int(.84*H):int(.975*H)];profile=gaussian_filter1d(sel.mean(axis=0),2);print('quantiles',np.quantile(profile,[0,.5,.75,.8,.9,.95,.98,.99,1]));
for threshold in (.06,.09,.12,.18):
 cand=binary_closing(profile>threshold,structure=np.ones(9));bl,n=label(cand);rows=[]
 for k in range(1,n+1):
  xs=np.flatnonzero(bl==k)
  if len(xs)>=8:rows.append((int(x0+xs[0]/scale),int(x0+xs[-1]/scale),round(float(profile[xs].mean()),2)))
 print(threshold,rows)
# Ink column strength (relative to surrounding wall) as we travel higher.
for left,right in [(359,408),(587,688),(863,910),(1121,1143)]:
 l,r=(round((a-x0)*scale) for a in [left,right]);pad=6;sco=residual[:,l:r].mean(axis=1);ss=gaussian_filter1d(sco,2);print((left,right),'rows',[(round(y0+yy/scale),round(float(np.median(ss[yy:yy+10])),2)) for yy in range(15,317,10)]);
