import runpy
import numpy as np

scope=runpy.run_path("build/berkeley-campus-detail/area-reviews/47/apron_face_detail.py")
loc=scope["local"]
mask=np.all((loc[:,:,1]>=98.57)&(loc[:,:,1]<=99.19),axis=1)
v=np.unique(np.round(loc[mask].reshape(-1,3),4),axis=0)
keep=(v[:,0]>=.52)&(v[:,0]<1.0)&(v[:,2]>=-.2)&(v[:,2]<=3.35)
print("edge points",v[keep].tolist())
