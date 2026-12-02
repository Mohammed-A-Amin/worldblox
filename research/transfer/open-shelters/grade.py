"""Measure the walking clearance and the roof overhead at the two mapped seats."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.buildings import _lattice
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

before = Path("build/berkeley-low-relief-paving")
after = Path("build/berkeley-open-shelters")
manifest = json.loads((after/"manifest.json").read_text())
origin = np.array(manifest["assembled_origin_east_up_south_m"])
grid = Grid(manifest["bounds_wsen"])
buildings, scenery, _ = load_map(grid, Path(".cache/osm"))
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
results = []
for f in manifest["features"]:
    if not any("open_shelter" in p for p in f["pieces"]):
        continue
    fid = f["id"]
    poly = next(p for i,p,_ in buildings if i==fid)
    xy = _lattice(poly.buffer(-0.15),0.25)
    benches = [b for b in scenery.features if b.kind=="bench" and poly.covers(b.geometry)]
    points = np.concatenate([xy,np.array([b.geometry.coords[0] for b in benches]).reshape(-1,2)])
    grades = survey.ground(*points.T)
    row = dict(id=fid,interior_sites=len(xy),bench_ids=[b.id for b in benches])
    roofs = []
    for label,folder in (("before",before),("after",after)):
        scene = trimesh.load(folder/"campus.glb",process=False)
        solid = np.zeros(len(points),bool)
        for n in scene.graph.nodes_geometry:
            if "_"+fid+"_" not in n:
                continue
            t,k=scene.graph[n]
            m=scene.geometry[k].copy()
            m.apply_transform(t)
            m.apply_translation(origin)
            m.merge_vertices(merge_norm=True,merge_tex=True)
            solid |= m.contains(np.column_stack((points[:,0],grades+1.6,points[:,1])))
            if n.endswith("_building"):
                roofs.append(mesh_heights(m,points))
        row[label]=dict(occupied_interior=int(solid[:len(xy)].sum()),occupied_at_benches=int(solid[len(xy):].sum()))
    row["overhead_sites"]=int(np.isfinite(roofs).all(axis=0).sum())
    row["max_roof_change_m"]=float(np.nanmax(abs(roofs[0]-roofs[1])))
    results.append(row)
    center=np.array(poly.centroid.coords[0])
    eye=center+[-7.8,6.7]
    cam=dict(name=fid,eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-origin).tolist(),
             target=([center[0],float(survey.ground(*center))+1.55,center[1]]-origin).tolist())
    (after/"cameras.json").write_text(json.dumps([cam]))
Path(__file__).with_name("berkeley.json").write_text(json.dumps(results,indent=2)+"\n")
print(results)
