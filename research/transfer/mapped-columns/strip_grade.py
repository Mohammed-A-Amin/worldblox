"""Leave one LAS point-source group out while refitting a column, reporting every fold."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh

from columns import extract, fit, outlines
from grade import metrics
from worldblox.grid import Grid


def run(folder):
    meta=json.loads((folder/"manifest.json").read_bytes())
    grid=Grid(meta["bounds_wsen"])
    src=json.loads((folder/"sources.json").read_bytes())
    provenance=src["survey"]["mapped_stone_columns"]
    profiles={r["way"]:r for r in provenance["profiles"]}
    trials=[]
    for way,polygon in outlines(grid,src["map"]["responses_sha256"]):
        if way not in profiles:
            continue
        ground=profiles[way]["rings"][0][0]+.2
        points=extract(grid,polygon.buffer(.2),provenance["dataset"],point_source_ids=True)
        for group in np.unique(points[:,5]):
            mask=points[:,5]==group
            record=dict(way=way,withheld_source=int(group),train_points=int((~mask).sum()))
            trials.append(record)
            result=fit(polygon,points[~mask],ground,masonry=provenance.get("masonry",False))
            if result is None:
                record["status"]="insufficient four-sided support"
                continue
            mesh,_=result
            floor,top=mesh.bounds[:,1]
            prism=trimesh.creation.extrude_polygon(polygon,top-floor)
            prism.vertices=prism.vertices[:,[0,2,1]]+[0,floor,0]
            test=points[mask][:,[0,2,1]]
            shaft=test[(test[:,1]>ground+1)&(test[:,1]<top-1)]
            if len(shaft):
                record.update(status="scored",profile=metrics(mesh,shaft),prism=metrics(prism,shaft))
            else:
                record["status"]="no withheld shaft points"
    return trials


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.folder),indent=2)+"\n")
