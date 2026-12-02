"""Compare exported terrain, paving and stripe tops along mapped crossings."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

root = Path(__file__).parent
pairs = json.loads((root / "curb-widths-berkeley.json").read_text())["pairs"]
base = Path("build/berkeley-curb-width-all")
candidate = Path("build/berkeley-low-relief-paving")
grid = Grid(json.loads((base / "manifest.json").read_bytes())["bounds_wsen"])
features = {f.id:f for f in load_map(grid, Path(".cache/osm"))[1].features}
sites = []
for row in pairs:
    line = features[row["crossing"]].centerline
    sites.extend(shapely.get_coordinates(shapely.line_interpolate_point(line,np.arange(.1,line.length,.2))))
xy = np.array(sites)
def measure(path):
    origin = json.loads((path/"manifest.json").read_bytes())["assembled_origin_east_up_south_m"]
    scene = trimesh.load(path/"campus.glb",process=False)
    layers = {k:np.full(len(xy),np.nan) for k in ("ground","paving","paint")}
    for n in scene.graph.nodes_geometry:
        material = n.split("_",2)[-1].rsplit("_",1)[0]
        if n.endswith("_ground"):
            layer = "ground"
        elif material.startswith("paint_"):
            layer = "paint"
        elif material in {"asphalt","pavers","concrete","gravel"}:
            layer = "paving"
        else:
            continue
        t,k = scene.graph[n]
        mesh = scene.geometry[k].copy()
        mesh.apply_transform(t)
        mesh.apply_translation(origin)
        lo,hi = mesh.bounds[:,[0,2]]
        ids = ((xy>=lo)&(xy<=hi)).all(axis=1)
        if ids.any():
            layers[layer][ids] = np.fmax(layers[layer][ids],mesh_heights(mesh,xy[ids]))
    return layers
layers = [measure(p) for p in (base,candidate)]
summary = {"crossings":len(pairs),"sites":len(xy)}
for key,ref in (("paving","ground"),("paint","paving")):
    delta = np.array([l[key]-l[ref] for l in layers])
    common = np.isfinite(delta).all(axis=0)
    summary[key] = dict(common=int(common.sum()),available=np.isfinite(delta).sum(axis=1).tolist(),
                        quantiles_10_50_90_m=np.quantile(delta[:,common],[.1,.5,.9],axis=1).T.tolist(),
                        positive=(delta[:,common]>.001).sum(axis=1).tolist())
(root/"pavement-relief.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary)
