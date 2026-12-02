"""Estimate sidewalk gaps from measured neighboring ways, keeping both sides of a target way hidden."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE=Path(__file__).parent
DATA=json.loads((HERE/"center-offsets.json").read_bytes())
FALLBACK=DATA["summary"]["fitted_gap_m"]

def descriptor(feature,side):
    line=feature.centerline
    mid=line.interpolate(.5,normalized=True)
    a,b=[line.interpolate(v,normalized=True) for v in (.4,.6)]
    axis=np.subtract(b.coords[0],a.coords[0])
    length=np.linalg.norm(axis)
    if not length:return None
    normal=np.array([-axis[1],axis[0]])/length*(1 if side=="right" else -1)
    return dict(way=feature.id,street=feature.tags.get("name",feature.id),kind=feature.tags["highway"],
                xy=np.array(mid.coords[0]),normal=normal)

def anchors(features,rows):
    by_id={f.id:f for f in features}
    result=[]
    for row in rows:
        d=descriptor(by_id[row["way"]],row["side"])
        if d is not None:result.append(d|{"gap":row["gap"]})
    return result

def predict(target,donors,policy):
    if target is None:return FALLBACK,0
    ranked=[]
    for d in donors:
        if d["way"]==target["way"]:continue
        distance=np.linalg.norm(d["xy"]-target["xy"])
        same=d["street"]==target["street"]
        if policy=="street":
            if not same or d["normal"]@target["normal"]<.7 or distance>250:continue
        else:
            if d["kind"]!=target["kind"] or distance>250:continue
        ranked.append((distance,d["gap"]))
    if not ranked:return FALLBACK,0
    nearest=sorted(ranked)[:3]
    return float(np.clip(np.median([v for _,v in nearest]),0,10)),len(nearest)

def fold(street):
    return int.from_bytes(sha256(street.encode()).digest()[:1],"big")%2

def run():
    summary={}
    for city,region in (("berkeley","berkeley-bike-stands"),("oakland","oakland-storey-baseline")):
        grid=Grid(json.loads((Path("build")/region/"manifest.json").read_bytes())["bounds_wsen"])
        a=anchors(load_map(grid,Path(".cache/osm"))[1].features,DATA["records"][city])
        targets=[d for d in a if city=="oakland" or fold(d["street"])==1]
        for mode in ("missing_way","unseen_street"):
            label=city+"_"+mode
            out=[]
            for t in targets:
                pool=[d for d in a if mode=="missing_way" or d["street"]!=t["street"]]
                row={"fixed_error":abs(t["gap"]-FALLBACK)}
                for policy in ("street","class"):
                    pred,count=predict(t,pool,policy)
                    row[policy+"_error"]=abs(pred-t["gap"]);row[policy+"_donors"]=count
                out.append(row)
            summary[label]={"sides":len(out)}
            for policy in ("fixed","street","class"):
                errors=np.array([r[policy+"_error"] for r in out]);base=np.array([r["fixed_error"] for r in out])
                summary[label][policy]=dict(median_m=float(np.median(errors)),p90_m=float(np.quantile(errors,.9)),
                    better=int((errors<base-.01).sum()),worse=int((errors>base+.01).sum()),
                    local_sides=sum(r.get(policy+"_donors",0)>0 for r in out))
    (HERE/"local-offsets.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)
if __name__=="__main__":run()
