"""Condition deck tracking on the actual approach meshes, then score comparable survey support."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
from discover import connections,local_arms,read_heights
from deck import fit

LAYERS={"ground","concrete","asphalt","pavers","wood","brick","gravel"}


def support(line,points,st,h):
    geo=shapely.points(points[:,:2])
    along=shapely.line_locate_point(line,geo)
    valid=(shapely.distance(line,geo)<.68)&(abs(points[:,2]-np.interp(along,st,h))<.15)
    edges=np.linspace(0,line.length,1+int(np.ceil(line.length)))
    count=np.histogram(along[valid],edges)[0]
    return float((count>=2).mean())


def run(base,directory):
    grid,net,ways,joins=connections(base,Path(".cache/osm"))
    queries={};rows={}
    for p in sorted(directory.glob("*-profile.npz")):
        fid=p.name.split("-")[0];f=net[fid];line=f.centerline
        arms=[local_arms(fid,j,net,ways,joins) for j in (0,-1)]
        queries[fid]=[np.array([a.interpolate(min(.75,a.length)).coords[0] for _,a in end]) for end in arms]
        st=np.load(p)["station"]
        queries[fid].append(shapely.get_coordinates(shapely.line_interpolate_point(line,st)))
    xy=np.vstack([v for query in queries.values() for v in query])
    levels=read_heights(base,xy,LAYERS);start=0
    for fid,query in queries.items():
        f=net[fid];line=f.centerline
        heights=[]
        for q in query:
            heights.append(levels[start:start+len(q)]);start+=len(q)
        ends=heights[:2];old=heights[-1]
        row=rows[fid]=dict(name=f.tags.get("name",""),decision="unresolved approach heights")
        if any(not np.isfinite(v).all() or np.ptp(v)>.30 for v in ends):continue
        anchors=[float(np.median(v)) for v in ends];row["anchors_m"]=anchors
        p=np.load(directory/(fid+"-0.npy"))
        try:st,h=fit(line,p,anchors=anchors)
        except ValueError:continue
        strips=[]
        for sid in np.unique(p[:,5]):
            q=p[p[:,5]==sid]
            if len(q)<20:continue
            try:_,other=fit(line,q,anchors=anchors)
            except ValueError:continue
            if support(line,q,st,other)>=.70 and np.quantile(abs(h-other),.9)<.18:strips.append(int(sid))
        coverage=support(line,p,st,h)
        row.update(coverage=coverage,strips=strips,median_change_m=float(np.nanmedian(abs(h-old))),
                   joins_m=[float(max(abs(v-h[k]))) for k,v in zip((0,-1),ends)])
        # A densely observed upper canopy can agree across strips. Require observations
        # on both halves of the width and an approach that already supports the route.
        widths=[]
        xy=p[:,:2];geo=shapely.points(xy);loc=shapely.line_locate_point(line,geo)
        center=shapely.get_coordinates(shapely.line_interpolate_point(line,loc))
        t=shapely.get_coordinates(shapely.line_interpolate_point(line,np.clip(loc+.05,0,line.length)))-center
        t/=np.maximum(1e-6,np.linalg.norm(t,axis=1))[:,None]
        side=((xy-center)*t[:,::-1]*[-1,1]).sum(axis=1)
        for sign in (-1,1):
            q=p[(side*sign>.12)&(side*sign<.65)]
            widths.append(support(line,q,st,h))
        row["lateral_coverage"]=widths
        row["decision"]="eligible" if (coverage>=.85 and len(strips)>=2 and min(widths)>=.65 and
            max(row["joins_m"])<.25 and row["median_change_m"]>.12) else "keep current mesh"
        np.savez(directory/(fid+"-anchored.npz"),station=st,height=h,baseline=old)
        q=np.load(directory/(fid+"-1.npy"))
        try:_,ref=fit(line,q,anchors=anchors)
        except ValueError:continue
        geo=shapely.points(q[:,:2]);u=shapely.line_locate_point(line,geo)
        # Count only metre stations with older returns near that flight's own fitted level.
        ok=(shapely.distance(geo,line)<.68)&(abs(q[:,2]-np.interp(u,st,ref))<.15)
        kept=np.isin(st.astype(int),np.unique(u[ok].astype(int)))
        if kept.any():row.update(older_samples=int(kept.sum()),older_returns=int(ok.sum()),
              older_mae_m=[float(np.mean(abs(v[kept]-ref[kept]))) for v in (old,h)])
    (directory/"anchored.json").write_text(json.dumps(rows,indent=2)+"\n")
    print([(k,v["name"],v.get("older_mae_m")) for k,v in rows.items() if v["decision"]=="eligible"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","directory"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
