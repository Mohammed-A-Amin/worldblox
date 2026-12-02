"""Fit independent approach planes on each side of the most discontinuous mapped joins."""
import json
import sys
from pathlib import Path
import numpy as np
import shapely
from shapely.ops import substring
from worldblox.grid import Grid
from worldblox.mapdata import load_map
sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def surface(xyz, origin, tangent):
    if not len(xyz):
        return dict(points=0)
    xy=xyz[:,:2]-origin
    ds=xy@tangent
    cross=xy@(tangent[::-1]*[-1,1])
    bins=np.floor(ds/.25).astype(int)
    cells=np.array([np.median(np.column_stack((ds,cross,xyz[:,2]))[bins==b],axis=0) for b in np.unique(bins)])
    record=dict(points=len(xyz),stations=len(cells),nearest_m=float(ds.min()))
    if len(cells)<4 or ds.min()>.65 or np.ptp(ds)<.65:
        return record
    design=np.c_[cells[:,0],np.ones(len(cells))]
    slope,h=np.linalg.lstsq(design,cells[:,2],rcond=None)[0]
    error=np.median(abs(design@[slope,h]-cells[:,2]))
    if error<=.12:
        record.update(height_m=float(h),slope=float(slope),median_residual_m=float(error))
    return record


def run(base, rows):
    grid=Grid(json.loads((base/"manifest.json").read_bytes())["bounds_wsen"])
    _,sc,_=load_map(grid,Path(".cache/osm"))
    lookup={f.id:f for f in sc.features}
    records=[]
    for row in rows:
        rec={k:row[k] for k in ("stair","path","join_deltas_m","stair_end","path_end")}
        for key,flight in [("primary","CA_AlamedaCo_3_2021"),("older","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
            sides={}
            for kind in ("stair","path"):
                f=lookup[row[kind]]
                line=f.centerline if row[kind+"_end"]==0 else f.centerline.reverse()
                start=np.array(line.coords[0]);v=np.array(line.interpolate(.2).coords[0])-start;v/=np.linalg.norm(v)
                width=min(.6,.35*f.geometry.area/line.length)
                area=substring(line,0,min(2.5,line.length)).buffer(width,cap_style="flat")
                pts=extract(grid,area,flight,classes=(2,))
                sides[kind]=surface(pts,start,v)
            if all("height_m" in t for t in sides.values()):
                sides["extrapolated_difference_m"]=sides["path"]["height_m"]-sides["stair"]["height_m"]
            rec[key]=sides
        records.append(rec)
    return records


if __name__=="__main__":
    rows=json.loads(Path(sys.argv[2]).read_bytes())
    cases=sorted((r for r in rows if r["complete"] and min(map(abs,r["join_deltas_m"]))>.25),
                 key=lambda r:-min(map(abs,r["join_deltas_m"])))
    print(json.dumps(run(Path(sys.argv[1]),cases),indent=2))
