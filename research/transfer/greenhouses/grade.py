"""Compare generated greenhouse roofs with ground-normalized airborne surface observations."""
import json
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import LineString, Point

from worldblox.buildings import _lattice, prepare_building
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

folders=[Path("build")/n for n in ("berkeley-open-shelters","berkeley-greenhouse-flat","berkeley-greenhouse-ridged")]
manifest=json.loads((folders[0]/"manifest.json").read_bytes())
origin=np.asarray(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"])
survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
obs=prepare_survey(grid,Path(".cache/worldblox"),source="alameda")
scenes=[trimesh.load(p/"campus.glb",process=False) for p in folders]
rows=[]
mapped = load_map(grid,Path(".cache/osm"))[0]
for fid,outline,t in mapped:
    if t.get("building")!="greenhouse":
        continue
    p=outline.intersection(grid.polygon)
    xy=_lattice(p.buffer(-.75),1.0)
    ring=_lattice(outline.buffer(6).difference(outline.buffer(1)).intersection(grid.polygon),1.0)
    model=prepare_building(p,t,survey)
    heights=[]
    for scene in scenes:
        n=next(n for n in scene.graph.nodes_geometry if "_"+fid+"_" in n and n.endswith("_building"))
        mat,key=scene.graph[n]
        mesh=scene.geometry[key].copy();mesh.apply_transform(mat)
        heights.append(mesh_heights(mesh,xy-origin[[0,2]])+origin[1]-model.wall_ground)
    roofs=np.array(heights)
    row=dict(id=fid,name=t.get("name"),clipped=not grid.polygon.covers(outline))
    for year,ground,top in (("2018",obs.reference_ground,obs.reference_surface),("2021",obs.observed_ground,obs.surface)):
        samples=ground(*ring.T)
        if not np.isfinite(samples).any():
            continue
        truth=top(*xy.T)-np.nanmedian(samples)
        valid=np.isfinite(truth)&(truth>1.4)&np.isfinite(roofs).all(axis=0)
        if not valid.any():
            continue
        truth=truth[valid]; est=roofs[:,valid]
        centered=est-np.median(est,axis=1)[:,None]-(truth-np.median(truth))
        row[year]=dict(sites=int(valid.sum()),reference_median_m=float(np.median(truth)),
                       median_absolute_error_m=np.median(abs(est-truth),axis=1).tolist(),
                       centered_median_absolute_error_m=np.median(abs(centered),axis=1).tolist())
    rows.append(row)
    if not row["clipped"]:
        ctr=np.asarray(p.centroid.coords[0])
        a,b,c,d=np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]
        if np.linalg.norm(b-a)<np.linalg.norm(d-a):
            a,b,c,d=b,c,d,a
        obstacles=[q for i,q,_ in mapped if i!=fid and q.distance(p)<30]
        choices=[]
        for angle in np.arange(64)*2*np.pi/64:
            direction=np.array([np.cos(angle),np.sin(angle)])
            for distance in (10,13,16,19):
                site=ctr+distance*direction
                sight=LineString([site,ctr])
                if any(q.intersects(sight) for q in obstacles) or p.distance(Point(site))<2:
                    continue
                gap=min((q.distance(sight) for q in obstacles),default=10)
                diagonal=min(abs(direction@((b-a)/np.linalg.norm(b-a))),abs(direction@((d-a)/np.linalg.norm(d-a))))
                choices.append((min(gap,2)+3*diagonal-abs(distance-16)/8,site))
        eye=max(choices,key=lambda choice:choice[0])[1]
        cam=dict(name=fid,eye=([eye[0],float(survey.ground(*eye))+1.7,eye[1]]-origin).tolist(),
                 target=([ctr[0],float(survey.ground(*ctr))+2.2,ctr[1]]-origin).tolist())
        (folders[-1]/"cameras.json").write_text(json.dumps([cam]))
report=dict(order=["original","flat_4.05m","ridged"],buildings=rows)
Path(__file__).with_name("results.json").write_text(json.dumps(report,indent=2)+"\n")
print(report)
