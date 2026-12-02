"""Grade campus junction fills against held-out street and landscape polygons after export."""
from pathlib import Path
import json

import numpy as np
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union
import trimesh

from trial import additions
from worldblox.buildings import _lattice
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

base=Path("build/berkeley-bike-stands")
folders=[base,Path("build/berkeley-junction-r2"),Path("build/berkeley-junction-r5"),Path("build/berkeley-junction-r2-built"),Path("build/berkeley-junction-r5-joined"),Path("build/berkeley-junction-r5-joined-overlap5")]
manifest=json.loads((base/"manifest.json").read_text())
origin=np.asarray(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"])
feats,s,src=load_map(grid,Path(".cache/osm"),building_passages=True)
patches=additions(grid,feats,s,src,Path(".cache/osm"),5)
small=additions(grid,feats,s,src,Path(".cache/osm"),2)
domain=unary_union([p.buffer(.35) for _,p,_ in patches+small])
# Sample a shared global lattice, deduplicating adjacent or overlapping junctions.
sites=[_lattice(p,.25) for p in shapely.get_parts(domain) if p.area>.05]
xy=np.unique(np.concatenate(sites),axis=0)
def ref(layer):
    features=json.loads(Path(f".cache/campus-surface-audit/berkeley-{layer}.geojson").read_text())
    union=unary_union([shapely.make_valid(shapely.transform(shape(f["geometry"]),grid.project,interleaved=False)) for f in features])
    return shapely.covers(union,shapely.points(xy))
street=ref(38);green=ref(12)
results={}
survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
nid,p,mat=max(patches,key=lambda row:row[1].area)
target=np.array(p.centroid.coords[0])
nearby=[f for f in s.features if f.kind=="road" and f.centerline is not None and f.centerline.distance(p)<1 and f.centerline.length>12]
road=min(nearby,key=lambda f:f.centerline.distance(p))
line=road.centerline; at=line.project(p.centroid)
eye=np.array(line.interpolate(at+6 if at+6<=line.length else max(0,at-6)).coords[0])
cam=dict(name=f"junction-{nid}",eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-origin).tolist(),target=([target[0],float(survey.ground(*target))+.13,target[1]]-origin).tolist())
for folder in folders:
    scene=trimesh.load(folder/"campus.glb",process=False)
    top=np.full(len(xy),np.nan);ground=top.copy()
    for node in scene.graph.nodes_geometry:
        land=node.endswith("_ground")
        if not land and not any(f"_{m}_" in node for m in ("concrete","asphalt","pavers","brick")):continue
        transform,key=scene.graph[node];mesh=scene.geometry[key].copy();mesh.apply_transform(transform);mesh.apply_translation(origin)
        lo,hi=mesh.bounds[:,[0,2]]
        ix=((xy>=lo)&(xy<=hi)).all(axis=1)
        if not ix.any():continue
        h=ground if land else top
        h[ix]=np.fmax(h[ix],mesh_heights(mesh,xy[ix]))
    paved=(top-ground>=-.005)&(top-ground<.22)
    if folder==base:baseline=paved.copy()
    else:(folder/"cameras.json").write_text(json.dumps([cam]))
    added=paved&~baseline
    results[folder.name]=dict(sites=len(xy),reference_street=int(street.sum()),paved_street=int((paved&street).sum()),
                              added=int(added.sum()),added_street=int((street&added).sum()),added_landscape=int((green&added).sum()),
                              added_neither=int((~street&~green&added).sum()),lost=int((baseline&~paved).sum()))
    results[folder.name]["median_added_relief_m"]=float(np.median((top-ground)[added])) if added.any() else None
    results[folder.name]["halves"]={}
    for label,half in (("west",xy[:,0]<grid.width/2),("east",xy[:,0]>=grid.width/2)):
        results[folder.name]["halves"][label]=dict(added=int((added&half).sum()),street=int((added&half&street).sum()),landscape=int((added&half&green).sum()))
Path(__file__).with_name("results.json").write_text(json.dumps(results,indent=2)+"\n")
print(results)
