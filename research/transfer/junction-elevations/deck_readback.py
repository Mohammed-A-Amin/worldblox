"""Evaluate three-lane approaches and locally consistent older-survey returns without endpoint anchors."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import LineString
from discover import connections,local_arms,read_heights
from anchor_trial import LAYERS


def run(base,updated,cache):
    grid,net,ways,joins=connections(base,Path(".cache/osm"))
    report={}
    for fid,r in json.loads((updated/"auto-bridge-grade.json").read_bytes()).items():
        if r["status"]!="packaged":continue
        line=net[fid].centerline
        arms=[local_arms(fid,i,net,ways,joins)[0][1] for i in (0,-1)]
        joint=LineString([*list(arms[0].coords)[::-1],*list(line.coords)[1:],*list(arms[1].coords)[1:]])
        st=np.linspace(0,joint.length,int(np.ceil(joint.length/.1))+1)
        xy=shapely.get_coordinates(shapely.line_interpolate_point(joint,st))
        t=np.gradient(xy,axis=0);normal=t[:,::-1]*[-1,1]/np.linalg.norm(t,axis=1)[:,None]
        lanes=np.vstack([xy+side*normal for side in (-.4,0,.4)])
        older=np.load(cache/(fid+"-1.npy"))
        geo=shapely.points(older[:,:2]);u=shapely.line_locate_point(line,geo)
        valid=(shapely.distance(line,geo)<.65)&(u>.1)&(u<line.length-.1)
        qs=[];zs=[]
        for j in range(int(np.ceil(line.length))):
            v=valid&(u>=j)&(u<j+1)
            if v.sum()<2:continue
            values=older[v,2]
            if np.ptp(values)>.30:continue
            qs.append(np.median(older[v,:2],axis=0));zs.append(np.median(values))
        row=report[fid]={"raw_reference_bins":len(qs),"samples_per_lane":len(xy)}
        query=np.vstack([lanes,np.array(qs).reshape(-1,2)])
        for label,folder in (("before",base),("after",updated)):
            hits=read_heights(folder,query,LAYERS)
            h=hits[:len(lanes)].reshape(3,-1)
            delta=abs(np.diff(h,axis=1))
            edge=(abs(st[:-1]-arms[0].length)<.45)|(abs(st[:-1]-arms[0].length-line.length)<.45)
            row[label]=dict(max_join_interval_m=float(np.nanmax(delta[:,edge])),
                            max_interval_m=float(np.nanmax(delta)),missing=int((~np.isfinite(h)).sum()),
                            raw_mae_m=float(np.mean(abs(hits[len(lanes):]-zs))) if qs else None)
    (updated/"walking-joins.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","updated","cache"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
