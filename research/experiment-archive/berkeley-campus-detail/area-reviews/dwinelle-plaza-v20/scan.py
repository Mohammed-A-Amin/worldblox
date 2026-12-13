from pathlib import Path
import numpy as np
import shapely
from benchmark_native import read
from returns_fit import extract
from worldblox.grid import Grid

here=Path(__file__).resolve().parent
base=here.parents[1]/'ground-photo-campus-v20-verified'
frame=read(here.parent/'dwinelle-east/frame.json')
o,u,v=map(np.asarray,(frame['start'],frame['along'],frame['outward']))
manifest=read(base/'Rebuilt/geometry/manifest.json')
g=Grid(manifest['bounds_wsen'])
region=shapely.Polygon([o+u*s+v*d for s,d in ((5,1.4),(35,1.4),(35,26),(5,26))])
for key,ds in [('new','CA_AlamedaCo_3_2021'),('old','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
    cloud=extract(g,region,ds,classes=(1,2,6))
    local=cloud[:,:2]-o
    points=np.column_stack((local@u,local@v,cloud[:,2],cloud[:,3:]))
    np.save(here/f'{key}.npy',points)
    s,d,y,*_=points.T
    print(key,len(s),flush=True)
    for a in np.arange(2,25.5,.16):
        choose=(s>16)&(s<24)&(d>=a)&(d<a+.16)&(y>83.5)&(y<86)
        if choose.sum()>=7:
            print(round(a+.08,2), len(y[choose]), *np.quantile(y[choose],[.2,.5,.8]).round(3),flush=True)
