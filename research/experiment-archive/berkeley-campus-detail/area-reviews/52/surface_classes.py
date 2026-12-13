from native import *
sys.path.insert(0,"research/transfer/return-roofs")
from returns_fit import extract
from shapely import Point
from worldblox.grid import Grid

for label, flight in [("2021","CA_AlamedaCo_3_2021"),("2018","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
    out=HERE/(label+"-surface-class6.npz")
    if not out.exists():
        pts=extract(Grid(), Point(MOUTH).buffer(5), flight, classes=(6,),
                    point_source_ids=True, intensity=True)
        np.savez_compressed(out, points=pts)
    pts=np.load(out)["points"]
    print(label,pts.shape,pts[:2])
    q=local(pts[:,[0,2,1]]-ORIGIN)
    for bottom,top in [(-3,-2),(-2,-1),(-1,0),(0,1)]:
        seen=(abs(q[:,0]-.32)<1.1)&(q[:,2]>=bottom)&(q[:,2]<top)
        print(bottom,seen.sum(),np.quantile(q[seen,1],[.1,.5,.9]) if seen.any() else [])
