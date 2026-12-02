"""Grade actual near-ground paving on a shared lattice around each rack row."""
from pathlib import Path
import json
import numpy as np
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union
import trimesh

from worldblox.buildings import _lattice
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights

base=Path("build/berkeley-rack-surfaces-gated")
folders=[base]+[Path("build/berkeley-rack-connect-"+v) for v in ("nearest","footway","all")]
manifest=json.loads((base/"manifest.json").read_text())
grid=Grid(manifest["bounds_wsen"])
origin=np.asarray(manifest["assembled_origin_east_up_south_m"])
buildings,scenery,_=load_map(grid,Path(".cache/osm"))
footprints=unary_union([p for _,p,_ in buildings])
def reference(layer):
    features=json.loads(Path(f".cache/campus-surface-audit/berkeley-{layer}.geojson").read_bytes())
    return unary_union([shapely.make_valid(shapely.transform(shape(f["geometry"]),grid.project,interleaved=False)) for f in features])
streets=reference(38); greens=reference(12)
points=[];ids=[]
for f in scenery.features:
    if f.kind=="bike_stands":
        domain=f.centerline.buffer(15).intersection(grid.polygon).difference(footprints)
        xy=_lattice(domain,.5)
        points.extend(xy);ids.extend([f.id]*len(xy))
xy=np.asarray(points); ids=np.asarray(ids)
sample=shapely.points(xy)
street=shapely.covers(streets,sample);green=shapely.covers(greens,sample)
results={};base_mask=None
for folder in folders:
    scene=trimesh.load(folder/"campus.glb",process=False)
    top=np.full(len(xy),np.nan);ground=top.copy()
    for node in scene.graph.nodes_geometry:
        isground=node.endswith("_ground")
        if not isground and not any(f"_{s}_" in node for s in ("concrete","asphalt","pavers","brick")):continue
        t,k=scene.graph[node];mesh=scene.geometry[k].copy();mesh.apply_transform(t);mesh.apply_translation(origin)
        lo,hi=mesh.bounds[:,[0,2]]
        ix=((xy>=lo)&(xy<=hi)).all(axis=1)
        if not ix.any():continue
        h=ground if isground else top
        h[ix]=np.fmax(h[ix],mesh_heights(mesh,xy[ix]))
    paving=(top-ground>=-.005)&(top-ground<.22)
    if base_mask is None:base_mask=paving.copy()
    added=paving&~base_mask
    result={}
    for fid in ["all",*np.unique(ids)]:
        ix=ids==fid if fid!="all" else np.ones(len(ids),bool)
        result[fid]=dict(sites=int(ix.sum()),reference_street=int((ix&street).sum()),
                         street_covered=int((ix&street&paving).sum()),landscape_covered=int((ix&green&paving).sum()),
                         added=int((ix&added).sum()),added_street=int((ix&added&street).sum()),
                         added_landscape=int((ix&added&green).sum()),loss=int((ix&base_mask&~paving).sum()))
    results[folder.name]=result
Path(__file__).with_name("connection-results.json").write_text(json.dumps(results,indent=2)+"\n")
print({k:v["all"] for k,v in results.items()})
