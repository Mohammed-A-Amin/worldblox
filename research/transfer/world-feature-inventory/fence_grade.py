"""Probe the assembled rails along mapped runs and across their mapped gate gaps."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, Point

from worldblox.grid import Grid
from worldblox.experiment import mesh_heights
from worldblox.mapdata import _measure, load_map
from worldblox.survey import prepare_survey

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cambridge", action="store_true")
cambridge=parser.parse_args().cambridge
before=Path("build/cambridge-passage-standard-final" if cambridge else "build/berkeley-open-shelters")
after=Path("build/cambridge-fence-rails" if cambridge else "build/berkeley-fence-rails")
manifest=json.loads((after/"manifest.json").read_text())
origin=np.array(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"])
survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
_,scenery,source=load_map(grid,Path(".cache/osm"))
objects={}
for url,digest in source["responses_sha256"].items():
    raw=(Path(".cache/osm")/(sha256(url.encode()).hexdigest()[:24]+".json")).read_bytes()
    assert sha256(raw).hexdigest()==digest
    for e in json.loads(raw)["elements"]:
        objects[e["type"],e["id"]]=e
features=[f for f in scenery.features if f.kind=="fence"]
probes=[];gates={}
for f in features:
    line=f.centerline
    points=shapely.line_interpolate_point(line,np.arange(.15,line.length-.10,.25))
    for p in points:
        if grid.polygon.covers(p):
            probes.append((f.id,f.material,p.coords[0],_measure(f.tags.get("height"),1.1)))
    way=objects["way",int(f.id[1:].split(":")[0])]
    mapped_line=LineString([grid.project(objects["node",n]["lon"],objects["node",n]["lat"]) for n in way["nodes"]])
    for n in way["nodes"]:
        node=objects["node",n]
        if node.get("tags",{}).get("barrier")!="gate" or n in gates:continue
        p=Point(grid.project(node["lon"],node["lat"]))
        if not grid.polygon.covers(p):continue
        width=_measure(node["tags"].get("width"),1.2)
        st=mapped_line.project(p)
        samples=shapely.line_interpolate_point(mapped_line,np.linspace(max(0,st-width/2+.05),min(mapped_line.length,st+width/2-.05),11))
        gates[n]=[f.material,list(shapely.get_coordinates(samples))]
for n,(mat,coords) in gates.items():
    probes.extend((f"gate-{n}",mat,p,1.1) for p in coords)
xz=np.array([r[2] for r in probes])
grade=survey.ground(*xz.T)
measurements=[]
for folder in (before,after):
    scene=trimesh.load(folder/"campus.glb",process=False)
    heights=np.full(len(xz),np.nan)
    for node in scene.graph.nodes_geometry:
        mat=node.rsplit("_",2)[-2] if "_" in node else ""
        if mat not in ("metal","wood"):continue
        transform,k=scene.graph[node]
        mesh=scene.geometry[k].copy();mesh.apply_transform(transform);mesh.apply_translation(origin)
        lo,hi=mesh.bounds[:,[0,2]]
        ids=((xz>=lo)&(xz<=hi)).all(axis=1)&np.array([r[1]==mat for r in probes])
        if ids.any():
            heights[ids]=np.fmax(heights[ids],mesh_heights(mesh,xz[ids])-grade[ids])
    measurements.append(heights)
report={}
for fid in sorted({r[0] for r in probes}):
    ix=[i for i,r in enumerate(probes) if r[0]==fid]
    expected=np.array([probes[i][3] for i in ix])
    report[fid]=dict(sites=len(ix),top_hits=[int((abs(h[ix]-expected)<.12).sum()) for h in measurements])
    if fid.startswith("gate-"):
        report[fid]["columns_with_any_material_surface"]=[int(np.isfinite(h[ix]).sum()) for h in measurements]
f=max(features,key=lambda f:f.centerline.length)
pos=f.centerline.interpolate(.5,normalized=True)
near=f.centerline.interpolate(.52,normalized=True)
d=np.asarray(near.coords[0])-pos.coords[0]; d/=np.linalg.norm(d)
eye=np.array(pos.coords[0])+3*d+4*np.array([-d[1],d[0]])
target=pos.coords[0]
cam=dict(name=f.id,eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-origin).tolist(),
         target=([target[0],float(survey.ground(*target))+.72,target[1]]-origin).tolist())
(after/"cameras.json").write_text(json.dumps([cam]))
Path(__file__).with_name("cambridge-fence-probes.json" if cambridge else "fence-probes.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
