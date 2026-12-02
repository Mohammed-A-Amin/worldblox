"""Predict openings using the coarse building envelope alone; grade against separate LoD3 polygons."""
from pathlib import Path
import sys
import json
from xml.etree import ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import Polygon
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tokyo-openings"))
from evaluate import BLDG, GML, ID, opening
from transfer_rows import regional_projection

def layout(poly,ground,height,count,phase=.55):
    result=[]
    for ring in (poly.exterior,*poly.interiors):
        pts=np.array(ring.coords)
        for a,b in zip(pts,pts[1:]):
            length=np.linalg.norm(b-a)
            if length<2.1:continue
            direction=(b-a)/length
            bays=max(1,round(length/3))
            for col in range(bays):
                x,y=a+(col+.5)/bays*(b-a)
                for floor in range(count):
                    result.append([x,y,ground+(floor+phase)*height/count,-direction[1],direction[0]])
    return np.asarray(result).reshape(-1,5)

def score(pred,truth,levels):
    centers=np.array([o.center for o in truth])
    normals=np.array([o.normal for o in truth])
    rr=[];cc=[]
    tree=cKDTree(centers)
    for j,near in enumerate(tree.query_ball_point(pred[:,:3],.45)):
        for k in near:
            if abs(pred[j,3:]@normals[k])>=np.cos(np.deg2rad(15)):
                rr.append(j);cc.append(k)
    edges=csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(pred),len(truth)))
    hit=int((maximum_bipartite_matching(edges,perm_type="column")>=0).sum())
    vertical=np.min(np.abs(levels[:,None]-centers[:,2]),axis=0)
    return dict(proposed=len(pred),truth=len(truth),matched=hit,vertical_only=int((vertical<=.45).sum()))

def run():
    results=[]
    cases=[]
    seen=set()
    for f in sorted(Path("build/tokyo-opening-audit").glob("*.gml")):
        proj=regional_projection(f)
        for _,b in ET.iterparse(f,events=("end",)):
            if b.tag!=BLDG+"Building":continue
            fid=b.get(ID)
            if fid in seen:
                b.clear();continue
            windows=list(b.iter(BLDG+"Window"))
            n=int(b.findtext(BLDG+"storeysAboveGround") or 0)
            solid=b.find(BLDG+"lod1Solid")
            if not windows or not 1<=n<=60 or solid is None:
                b.clear();continue
            horizontal=[]; zs=[]
            for ext in solid.iter(GML+"exterior"):
                ring=ext.find(".//"+GML+"LinearRing/"+GML+"posList")
                if ring is None:continue
                xyz=np.fromstring(ring.text,sep=" ").reshape(-1,3)
                zs.extend(xyz[:,2])
                if np.ptp(xyz[:,2])>.05:continue
                x,y=proj.transform(xyz[:,1],xyz[:,0])
                p=Polygon(np.column_stack((x,y)))
                if p.is_valid and p.area>1:horizontal.append((np.mean(xyz[:,2]),p))
            if not horizontal or max(zs)-min(zs)<2:
                b.clear();continue
            ground=min(zs); h=max(zs)-ground
            geom=shapely.union_all([p for z,p in horizontal if abs(z-ground)<.1]).simplify(.15)
            polys=[p for p in shapely.get_parts(geom) if p.geom_type=="Polygon"]
            truth=[o for w in windows if (o:=opening(w,None,proj)) is not None]
            if not polys or not truth:
                b.clear();continue
            seen.add(fid)
            row=dict(id=fid,file=f.stem,floors=n)
            for name,count in (("height_only",max(1,round(h/3.2))),("mapped_floors",n)):
                pred=np.vstack([layout(p,ground,h,count) for p in polys])
                levels=ground+(np.arange(count)+.55)*h/count
                row[name]=score(pred,truth,levels)
            cases.append((row,truth,polys,ground,h,n))
            results.append(row)
            b.clear()
    # Tune vertical placement on Tokyo only, weighting each building equally.
    def vertical_recall(case, scale, phase):
        row, truth, _, ground, height, count = case
        levels = ground + (np.arange(count)+phase)*height*scale/count
        target = np.array([w.center[2] for w in truth])
        return (np.min(abs(levels[:,None]-target),axis=0)<=.45).mean()
    train = [case for case in cases if case[0]["file"].startswith("533")]
    options = [(s,v) for s in (1.,.95,.90,.85) for v in (.55,.4,.7)]
    scale,phase=max(options,key=lambda pair: np.mean([vertical_recall(c,*pair) for c in train]))
    for row,truth,polys,ground,height,count in cases:
        pred=np.vstack([layout(p,ground,height*scale,count,phase) for p in polys])
        levels=ground+(np.arange(count)+phase)*height*scale/count
        row["tokyo_calibrated"]=score(pred,truth,levels)
    summary={}
    for city,prefix in (("Tokyo","533"),("Osaka","523")):
        rows=[r for r in results if r["file"].startswith(prefix)]
        summary[city]=dict(buildings=len(rows))
        for name in ("height_only","mapped_floors","tokyo_calibrated"):
            summary[city][name]={k:sum(r[name][k] for r in rows) for k in ("proposed","truth","matched","vertical_only")}
    Path(__file__).with_name("results.json").write_text(json.dumps(dict(scale=scale,phase=phase,summary=summary,buildings=results),indent=2)+"\n")
    print(summary)
if __name__=="__main__":run()
