"""Check the inferred deck clearance against ground returns outside each bridge footprint."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
from discover import connections,read_heights,extract


def run(base,out,comparison=None):
    grid,net,_,_=connections(base,Path(".cache/osm"))
    results={}
    folders=(base,out) if comparison is None else (base,comparison,out)
    for fid,r in json.loads((out/"auto-bridge-grade.json").read_bytes()).items():
        if r["status"]!="packaged":continue
        geom=net[fid].geometry
        area=geom.buffer(10).difference(geom.buffer(.15))
        row=results[fid]={}
        for label,dataset in (("primary","CA_AlamedaCo_3_2021"),("older","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")):
            pts=extract(grid,area,dataset,classes=(2,))
            # Equal weight per occupied square metre limits the influence of uneven scan density.
            cells=np.floor(pts[:,:2]).astype(int)
            if not len(cells):continue
            _,ix=np.unique(cells,axis=0,return_inverse=True)
            groups=np.split(np.argsort(ix),np.cumsum(np.bincount(ix))[:-1])
            q=np.array([np.median(pts[g,:3],axis=0) for g in groups])
            heights=np.array([read_heights(folder,q[:,:2],{"ground"}) for folder in folders])
            common=np.isfinite(heights).all(axis=0)
            changed=common & (np.max(abs(heights-heights[0]),axis=0)>.015)
            row[label]=dict(cells=len(q),changed=int(changed.sum()),mae_changed_m=(
                np.abs(heights[:,changed]-q[changed,2]).mean(axis=1).tolist() if changed.any() else []))
            if comparison is not None:
                row[label]["packages"]=[folder.name for folder in folders]
                row[label]["common_cells"]=int(common.sum())
    filename="bank-readback.json" if comparison is None else "bank-comparison.json"
    (out/filename).write_text(json.dumps(results,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","out"):p.add_argument(k,type=Path)
    p.add_argument("--comparison",type=Path,help="Intermediate package to score on the same changed cells")
    run(**vars(p.parse_args()))
