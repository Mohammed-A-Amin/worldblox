"""Inspect the lowest spatially replicated last-return layer across a linked stair and path."""
import json
from pathlib import Path
import sys
import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import substring
from worldblox.grid import Grid
from worldblox.mapdata import load_map
sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def collect(base, ids):
    g=Grid(json.loads((base/"manifest.json").read_bytes())["bounds_wsen"])
    _,s,_=load_map(g,Path(".cache/osm"))
    stair,path=[next(f for f in s.features if f.id==i).centerline for i in ids]
    line=LineString([*stair.coords,*list(path.coords)[1:]])
    reach=substring(line,stair.length-7,stair.length+9)
    region=reach.buffer(.70,cap_style="flat")
    result={}
    for year,name in [("primary","CA_AlamedaCo_3_2021"),("older","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
        a=extract(g,region,name,classes=(0,1,2,6,8),point_source_ids=True)
        a=a[a[:,3]==a[:,4]]
        ds=shapely.line_locate_point(line,shapely.points(a[:,:2]))
        pts=shapely.get_coordinates(shapely.line_interpolate_point(line,ds))
        vec=shapely.get_coordinates(shapely.line_interpolate_point(line,ds+.01))-pts
        cross=(vec[:,::-1]*[-1,1])/np.linalg.norm(vec,axis=1)[:,None]
        lateral=np.sum((a[:,:2]-pts)*cross,axis=1)
        result[year]=np.column_stack((ds-stair.length,lateral,a[:,2],a[:,5])).round(4).tolist()
    return result


if __name__=="__main__":
    print(json.dumps(collect(Path(sys.argv[1]),sys.argv[2:4])))
