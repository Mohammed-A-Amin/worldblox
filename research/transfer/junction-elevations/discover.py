"""Find mapped pedestrian bridge ends and test coherent survey decks without choosing a site."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import substring
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from deck import fit
from audit import read_heights
sys.path.append(str(Path(__file__).resolve().parent.parent/"return-roofs"))
from returns_fit import extract


def connections(folder,cache):
    m=json.loads((folder/"manifest.json").read_bytes())
    grid=Grid(m["bounds_wsen"])
    _,sc,src=load_map(grid,cache)
    ways={}
    for url,check in src["responses_sha256"].items():
        raw=(cache/(sha256(url.encode()).hexdigest()[:24]+".json")).read_bytes()
        assert sha256(raw).hexdigest()==check
        ways.update({f"w{e['id']}":e["nodes"] for e in json.loads(raw)["elements"] if e["type"]=="way"})
    network={f.id:f for f in sc.features if f.kind in {"bridge","steps","road"} and f.id in ways and f.centerline is not None}
    joins=defaultdict(list)
    for fid,f in network.items():
        for i,n in enumerate(ways[fid]):joins[n].append((fid,i))
    return grid,network,ways,joins


def local_arms(fid,end,network,ways,joins):
    arms=[]
    for other,i in joins[ways[fid][end]]:
        if other==fid:continue
        geometry=network[other].centerline
        coords=list(geometry.coords)
        if len(coords)!=len(ways[other]):continue
        for part in (coords[i::-1],coords[i:]):
            if len(part)<2:continue
            line=substring(LineString(part),0,4)
            if line.length>.4:arms.append((other,line))
    return arms


def estimate(line,points):
    coords=shapely.points(points[:,:2])
    inside=shapely.distance(line,coords)<.68
    q=points[inside]
    if len(q)<10 or np.ptp(q[:,2])<.06:return None
    st,h=fit(line,q)
    loc=shapely.line_locate_point(line,shapely.points(q[:,:2]))
    supported=(abs(q[:,2]-np.interp(loc,st,h))<.15)
    bins=np.unique(np.minimum((loc[supported]/1.).astype(int),int(np.ceil(line.length))-1))
    return st,h,len(bins)/np.ceil(line.length)


def run(folder,out):
    grid,net,ways,joins=connections(folder,Path(".cache/osm"))
    out.mkdir(parents=True,exist_ok=True);candidates=[];points={};rows={}
    for fid,f in net.items():
        if f.kind!="bridge":continue
        row=rows[fid]=dict(name=f.tags.get("name",""),length_m=f.centerline.length,decision="outside scope")
        if not grid.polygon.covers(f.geometry) or f.tags.get("highway") not in {"footway","pedestrian","path","cycleway"} or f.centerline.length<4:continue
        line=f.centerline
        arms=[local_arms(fid,i,net,ways,joins) for i in (0,-1)]
        row["approaches"]=[[other for other,_ in end] for end in arms]
        if not all(arms):row["decision"]="unconnected endpoint";continue
        region=shapely.union_all([line,*[a for end in arms for _,a in end]]).buffer(1.6)
        scans=[]
        for i,dataset in enumerate(("CA_AlamedaCo_3_2021","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")):
            file=out/(fid+f"-{i}.npy")
            if not file.exists():np.save(file,extract(grid,region,dataset,classes=(0,1,2,6,8),point_source_ids=True))
            scans.append(np.load(file))
        model=estimate(line,scans[0])
        if model is None:row["decision"]="insufficient primary returns";continue
        st,h,cov=model;row["primary_coverage"]=cov
        # Fit each end from the adjoining way, omitting the shared node's first half metre.
        arm_levels=[]
        for end in arms:
            levels=[]
            for _,arm in end:
                est=estimate(substring(arm,.5,arm.length),scans[0]) if arm.length>1.5 else None
                if est is not None and est[2]>=.65:levels.append(float(est[1][0]))
            arm_levels.append(levels)
        jumps=[max((abs(v-h[i]) for v in levels),default=100) for i,levels in zip((0,-1),arm_levels)]
        row["survey_end_discrepancies_m"]=jumps
        strip_fits=[estimate(line,scans[0][scans[0][:,5]==s]) for s in np.unique(scans[0][:,5])]
        strips=[v for v in strip_fits if v is not None and v[2]>=.7]
        row["agreeing_strips"]=sum(np.quantile(abs(v[1]-h),.9)<.18 for v in strips).item() if strips else 0
        xy=shapely.get_coordinates(shapely.line_interpolate_point(line,st));points[fid]=xy
        np.savez(out/(fid+"-profile.npz"),station=st,height=h)
        row["decision"]="fit"
        candidates.append((fid,h,scans[1]))
    surface=read_heights(folder,np.vstack(list(points.values())),{"ground","concrete","asphalt","wood","pavers","brick","gravel"})
    at=0
    for fid,h,older in candidates:
        row=rows[fid];line=net[fid].centerline
        before=surface[at:at+len(h)];at+=len(h)
        row["median_change_m"]=float(np.nanmedian(abs(before-h)))
        row["export_join_m"]=[]
        for i,arm in zip((0,-1),[local_arms(fid,j,net,ways,joins) for j in (0,-1)]):
            # Read assembled walking height on the approach side of the connection.
            xy=np.array([a.interpolate(min(.65,a.length)).coords[0] for _,a in arm])
            support=read_heights(folder,xy,{"ground","concrete","asphalt","wood","pavers","brick","gravel"})
            row["export_join_m"].append(float(np.max(abs(h[i]-support))))
        row["decision"]="eligible" if (row["primary_coverage"]>=.85 and row["agreeing_strips"]>=2 and
            max(row["survey_end_discrepancies_m"])<=.22 and max(row["export_join_m"])<=.25 and
            row["median_change_m"]>.12) else "keep current mesh"
        test=estimate(line,older)
        if test is not None:
            row["older_coverage"]=test[2];row["older_mae_m"]=[float(np.nanmean(abs(v-test[1]))) for v in (before,h)]
    (out/"discovery.json").write_text(json.dumps(rows,indent=2)+"\n")
    print([(k,v["name"],v.get("older_mae_m")) for k,v in rows.items() if v["decision"]=="eligible"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("folder","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
