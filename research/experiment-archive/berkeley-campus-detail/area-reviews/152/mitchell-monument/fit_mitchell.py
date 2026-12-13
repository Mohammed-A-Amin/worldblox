"""Fit the photographed spherical cap and confirm the older flight independently."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

here=Path(__file__).parent
primary=np.load(here/'CA_AlamedaCo_3_2021.npy')
reference=np.load(here/'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018.npy')
anchor=np.array([795.22,327.10,99.71])
ra=np.linalg.norm(primary[:,:2]-anchor[:2],axis=1)
observed=primary[(ra<.4)&(primary[:,2]>99.71),:3]
s=least_squares(lambda p: np.linalg.norm(observed-p[:3],axis=1)-p[3],np.r_[anchor,.255],
                bounds=(np.r_[anchor-[.2,.2,.12],.215],np.r_[anchor+[.2,.2,.12],.305]),
                loss='huber',f_scale=.028)
cp,rad=s.x[:3],s.x[3]; r=np.linalg.norm(primary[:,:2]-cp[:2],axis=1); r0=np.linalg.norm(reference[:,:2]-cp[:2],axis=1)
g=primary[(r>.90)&(r<2.7)&(primary[:,2]>98.16)&(primary[:,2]<98.43),2]
g0=reference[(r0>.90)&(r0<2.7)&(reference[:,2]>98.10)&(reference[:,2]<98.38),2]
shift=float(np.median(g)-np.median(g0))
held=reference[(r0<.525)&(reference[:,2]>99.6),:3]
shifted=held+[0,0,shift]
print('sphere',cp,rad,'samples',len(observed),'error',np.quantile(abs(s.fun),[.5,.9,1]))
print('old',held,np.linalg.norm(shifted-cp,axis=1)-rad,'shift',shift)
print('grade',np.quantile(g,[.1,.5,.9]),'old',np.quantile(g0,[.1,.5,.9]))
reg={'orb_center_east_south_up_m':cp.tolist(),'orb_radius_m':float(rad),'orb_median_error_m':float(np.median(abs(s.fun))),
     'orb_primary_fit_samples':len(observed),'heldout_points_east_south_up_m':held.tolist(),
     'heldout_pavement_vertical_shift_m':shift,'local_primary_pavement_navd88_m':float(np.median(g))}
(here/'mitchell-fit.json').write_text(json.dumps(reg,indent=2))
