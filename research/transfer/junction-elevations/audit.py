"""Compare shared pedestrian path junctions, in-place mesh elevations and two dated ground surveys."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import laspy
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point
from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS
sys.path.append(str(Path(__file__).resolve().parent.parent/"world-feature-inventory"))
from waste_baskets import read_heights


def junctions(grid,sources):
    obj={}
    for url,digest in sources["map"]["responses_sha256"].items():
        raw=(Path(".cache/osm")/(sha256(url.encode()).hexdigest()[:24]+".json")).read_bytes()
        assert sha256(raw).hexdigest()==digest
        for el in json.loads(raw)["elements"]:obj[el["type"],el["id"]]=el
    neighbors=defaultdict(set)
    for (kind,i),el in obj.items():
        tags=el.get("tags",{})
        if kind!="way" or tags.get("highway") not in {"footway","path","pedestrian","cycleway"}:continue
        if any(tags.get(k,"no")!="no" for k in ("indoor","bridge","tunnel","covered","area")):continue
        if any(tags.get(k,"0")!="0" for k in ("layer","level")):continue
        for a,b in zip(el["nodes"],el["nodes"][1:]):
            if a!=b:neighbors[a].add(b);neighbors[b].add(a)
    def xy(i):
        v=obj["node",i]
        return np.array(grid.project(v["lon"],v["lat"]))
    probes=[]
    for i,arms in sorted(neighbors.items()):
        if len(arms)<3:continue
        center=xy(i)
        if not grid.polygon.covers(Point(center)):continue
        probes.append((i,*center))
        for other in sorted(arms):
            vec=xy(other)-center
            for d in (1.,2.,4.):
                if d<np.linalg.norm(vec):
                    pt=center+d*vec/np.linalg.norm(vec)
                    if grid.polygon.covers(Point(pt)):probes.append((i,*pt))
    return np.array(probes)


def sample(dataset,xy,grid):
    tree=cKDTree(xy)
    rows=[]
    for f in sorted((Path(".cache/worldblox/survey/raw")/dataset/"ept-data").glob("*.laz")):
        las=laspy.read(f,laz_backend=laspy.LazBackend.Lazrs)
        mask=(np.asarray(las.classification)==2)&~np.asarray(las.withheld,dtype=bool)
        if not mask.any():continue
        east,south=grid.project(np.degrees(np.asarray(las.x)[mask]/GEODETIC_RADIUS),
                                np.degrees(np.arctan(np.sinh(np.asarray(las.y)[mask]/GEODETIC_RADIUS))))
        pos=np.column_stack([east,south])
        use=tree.query(pos,distance_upper_bound=1.3)[0]<1.3
        if use.any():rows.append(np.column_stack([pos[use],np.asarray(las.z)[mask][use]]))
    if not rows:return np.full(len(xy),np.nan)
    pts=np.vstack(rows);index=cKDTree(pts[:,:2])
    heights=[]
    for center,idx in zip(xy,index.query_ball_point(xy,1.3)):
        q=pts[idx]
        if len(q)<5:heights.append(np.nan);continue
        p=q[:,:2]-center
        design=np.column_stack([p,np.ones(len(p))])
        fit=np.linalg.lstsq(design,q[:,2],rcond=None)[0]
        good=abs(design@fit-q[:,2])<.1
        if good.sum()<5 or good.mean()<.75 or np.linalg.eigvalsh(np.cov(p[good].T)).min()<.035:
            heights.append(np.nan);continue
        heights.append(np.linalg.lstsq(design[good],q[good,2],rcond=None)[0][-1])
    return np.array(heights)


def run(folder,out):
    m=json.loads((folder/"manifest.json").read_bytes());grid=Grid(m["bounds_wsen"])
    probes=junctions(grid,json.loads((folder/"sources.json").read_bytes()));xy=probes[:,1:3]
    terrain=read_heights(folder,xy,{"ground"})
    paving=read_heights(folder,xy,{"concrete","pavers","brick","asphalt","gravel"})
    out.parent.mkdir(parents=True,exist_ok=True)
    signals=[sample(name,xy,grid) for name in ("CA_AlamedaCo_3_2021","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]
    np.savez(out,probes=probes,terrain=terrain,paving=paving,primary=signals[0],older=signals[1])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("folder","out"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.folder,a.out)
