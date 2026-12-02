"""Find repeated, survey-resolved elevation breaks close to mapped retaining walls."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import shapely
from flight import read_ground
from worldblox.grid import Grid
sys.path.append(str(Path(__file__).resolve().parents[1]/"retaining-walls"))
from stations import mapped_walls


def edge(points,center,tangent):
    normal=np.array([tangent[1],-tangent[0]])
    delta=points[:,:2]-center
    along=delta@tangent;across=delta@normal
    heights=[];xs=[]
    for x in np.arange(-1.9,2,.2):
        mask=(np.abs(along)<.85)&(abs(across-x)<.12)
        if mask.sum()>=2:
            heights.append(np.median(points[mask,2]));xs.append(x)
    xs=np.array(xs);z=np.array(heights)
    best=None
    for j in range(3,len(xs)-2):
        gap=xs[j]-xs[j-1];offset=(xs[j]+xs[j-1])/2
        if abs(offset)>.9 or gap>.45:continue
        hi=z[j:j+3];lo=z[j-3:j]
        if np.ptp(hi)>.18 or np.ptp(lo)>.18:continue
        jump=np.median(hi)-np.median(lo)
        if jump<.35:continue
        if best is None or jump>best["rise"]:
            best=dict(offset=float(offset),rise=float(jump),high=float(np.median(hi)),low=float(np.median(lo)))
    return best


def run(base,out):
    m=json.loads((base/"manifest.json").read_bytes());g=Grid(m["bounds_wsen"])
    src=json.loads((base/"sources.json").read_bytes())["wall_terrain_transfer"]
    walls={i:l for i,l,_ in mapped_walls(base,g)}
    reports=[]
    for r in src["trial"]:
        c=np.array(r["center"]);bounds=(*c-9,*c+9)
        flights=[read_ground(g,bounds,k) for k in ("CA_AlamedaCo_3_2021","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]
        line=walls[r["way"]];s=line.project(shapely.Point(c));rows=[]
        for u in np.arange(max(.6,s-4),min(line.length-.6,s+4)+.001,.5):
            xy=np.array(line.interpolate(u).coords[0])
            tangent=np.array(line.interpolate(u+.35).coords[0])-line.interpolate(u-.35).coords[0]
            if np.linalg.norm(tangent)<.5:continue
            tangent/=np.linalg.norm(tangent)
            a,b=[edge(p,xy,tangent) for p in flights]
            corroboration=None
            if a:
                normal=np.array([tangent[1],-tangent[0]])
                delta=flights[1][:,:2]-xy
                side=delta@normal-a["offset"]
                band=np.abs(delta@tangent)<1.25
                low=flights[1][band&(side<-.25)&(side>-.95),2]
                high=flights[1][band&(side>.25)&(side<.95),2]
                if min(len(low),len(high))>=2:
                    corroboration=dict(low_count=len(low),high_count=len(high),
                        low=float(np.median(low)),high=float(np.median(high)),
                        rise_error=float(np.median(high)-np.median(low)-a["rise"]))
            rows.append(dict(station=u,construction=a,older=b,older_side_bands=corroboration))
        reports.append(dict(way=r["way"],tile=r["tile"],rows=rows))
    out.write_text(json.dumps(reports,indent=2)+"\n")
    rows=[v for r in reports for v in r["rows"]]
    pairs=[v for v in rows if v["construction"] and v["older"]]
    print(len(rows),sum(bool(v["construction"]) for v in rows),len(pairs),"checked / detected / paired")
    if pairs:
        print("median paired offsets and rises",np.median([abs(v["older"]["offset"]-v["construction"]["offset"]) for v in pairs]),np.median([abs(v["older"]["rise"]-v["construction"]["rise"]) for v in pairs]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
