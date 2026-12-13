"""Compare V21, mapped creek spans, and all-class LiDAR coverage."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import laspy
import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString

from benchmark_native import once,load_place
from grade_native_crossings import local_meshes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS,_mercator,_intersects

HERE=Path(__file__).resolve().parent
DETAIL=HERE.parents[1]
BASE=DETAIL/"ground-photo-campus-v21-verified"
MAP=Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
FLIGHTS=("CA_AlamedaCo_3_2021","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")
PIDS=[109187414,1224670953,109187411,109187418,1224670947,1224670945,1224670952]


def mapctx():
    grid=Grid()
    elements=json.loads(MAP.read_bytes())["elements"]
    nodes={r["id"]:grid.project(r["lon"],r["lat"]) for r in elements if r["type"]=="node"}
    ways={r["id"]:(LineString([nodes[x] for x in r["nodes"]]),r) for r in elements
          if r["type"]=="way" and r.get("tags",{}).get("highway") and len(r["nodes"])>=2}
    return grid,ways


def crop(dataset,grid,line,pid):
    local=HERE/f"{pid}-{dataset}.npz"
    if local.exists():
        return np.load(local)["cloud"]
    x0,y0,x1,y1=line.buffer(11).bounds
    x,y=_mercator(*grid.lonlat(np.array([x0,x1]),np.array([y0,y1])))
    bbox=(x.min(),y.min(),x.max(),y.max())
    cache=Path(".cache/worldblox/survey/raw")/dataset
    cube=json.loads((cache/"ept.json").read_bytes())["bounds"]
    paths=[p for p in (cache/"ept-data").glob("*.laz") if _intersects(p.stem,bbox,cube)]
    def run(path):
        las=laspy.read(path);x,y=np.asarray(las.x),np.asarray(las.y)
        m=(x>=bbox[0])&(x<=bbox[2])&(y>=bbox[1])&(y<=bbox[3])&(~np.asarray(las.withheld,dtype=bool))
        g=np.degrees(x[m]/GEODETIC_RADIUS),np.degrees(np.arctan(np.sinh(y[m]/GEODETIC_RADIUS)))
        coords=np.transpose(grid.project(*g))
        return np.c_[coords,np.asarray(las.z)[m],np.asarray(las.classification)[m]]
    with ThreadPoolExecutor(max_workers=4) as executor:
        out=np.concatenate(list(executor.map(run,paths)))
    np.savez_compressed(local,cloud=out)
    return out


def report(pid,grid,ways,scene):
    path,element=ways[pid]
    point=np.array(path.interpolate(.5,normalized=True).coords[0])
    local=local_meshes(BASE,point,path.length/2+12,packed=scene)
    ts=np.linspace(0,path.length,int(path.length)+1)
    control=np.array([path.interpolate(s).coords[0] for s in ts])
    initial=[mesh_heights(local[k],control) for k in ("walking","ground","context")]
    cloud=[crop(ds,grid,path,pid) for ds in FLIGHTS]
    fs=[]
    for item in cloud:
        tree=cKDTree(item[:,:2])
        rows=[]
        for i,p in enumerate(control):
            indexes=tree.query_ball_point(p,.8)
            cut=item[indexes,2:]
            keep=(cut[:,0]>initial[1][i]-1)&(cut[:,0]<initial[1][i]+3.3)
            cut=cut[keep]
            cut=cut[cut[:,0].argsort()]
            modes=[]
            for group in np.split(cut,np.flatnonzero(np.diff(cut[:,0])>.15)+1):
                if len(group)>1:
                    c,n=np.unique(group[:,1],return_counts=True)
                    modes.append([len(group),round(float(np.median(group[:,0])),2),dict(zip(c.tolist(),n.tolist()))])
            rows.append(modes)
        fs.append(rows)
    print(pid,np.round(np.array(path.coords),2).tolist(),element["tags"],flush=True)
    for s,w,g,v,a,b in zip(ts,*initial,*fs,strict=True):
        print(f"{s:.1f} [{w:.2f},{g:.2f},{v:.2f}]",a,b,flush=True)
    source_joints=set(element["nodes"])
    siblings={}
    for key,(line,w) in ways.items():
        if key!=pid and source_joints & set(w["nodes"]):
            siblings[key]=[w["tags"],line.length,[w["nodes"].index(x) for x in source_joints&set(w["nodes"])]]
    print("joins",siblings,flush=True)


if __name__=="__main__":
    grid,ways=mapctx()
    packed=load_place(once(BASE))
    for pid in PIDS:
        report(pid,grid,ways,packed)
