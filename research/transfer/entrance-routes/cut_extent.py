"""Read terrain in the cut footprint, adjacent ground, and both sides of tile borders."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.ops import unary_union

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("control",type=Path)
parser.add_argument("trial",type=Path)
parser.add_argument("--inset",type=float,default=.001)
args = parser.parse_args()
manifest = json.loads((args.trial/"manifest.json").read_bytes())
grid = Grid(manifest["bounds_wsen"])
origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
_, scene, _ = load_map(grid,Path(".cache/osm"),building_passages=True)
stairs = unary_union([f.geometry for f in scene.features if f.kind == "steps"])
scenes = [trimesh.load(p/"campus.glb",process=False) for p in (args.control,args.trial)]
diffs = {"inside":[], "outside":[]}
twin = {}
for tile in grid.tiles():
    w,n,e,s = tile.bounds
    x,z = np.meshgrid(np.arange(w+.125,e,.25),np.arange(n+.125,s,.25))
    xy = np.column_stack((x.ravel(),z.ravel()))
    nearby = shapely.intersection(stairs,shapely.box(w-2,n-2,e+2,s+2))
    if not nearby.is_empty:
        xy = xy[shapely.intersects_xy(nearby.buffer(1.0), *xy.T)]
    else:
        xy = xy[:0]
    bounds = []
    for side,low,high in [('N',w,e),('S',w,e),('W',n,s),('E',n,s)]:
        a = np.arange(low+.125,high,.25)
        edge = n+args.inset if side=='N' else s-args.inset if side=='S' else w+args.inset if side=='W' else e-args.inset
        b = np.full_like(a,edge)
        bounds.append(np.column_stack((a,b) if side in ('N','S') else (b,a)))
    samples = np.vstack([xy,*bounds])
    values = []
    for assembled in scenes:
        transform,key = assembled.graph[tile.key+"_ground"]
        mesh = assembled.geometry[key].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation(origin)
        values.append(mesh_heights(mesh,samples))
    h = values[1]-values[0]
    if len(xy):
        inside = shapely.intersects_xy(nearby,*xy.T)
        diffs["inside"].extend(h[:len(xy)][inside])
        diffs["outside"].extend(h[:len(xy)][~inside])
    start = len(xy)
    for side,edge in zip("NSWE",bounds):
        twin[tile.row,tile.col,side] = values[1][start:start+len(edge)]
        start += len(edge)
seams = []
for (r,c,side),values in twin.items():
    neighbor = (r-1,c,'S') if side=='N' else (r,c-1,'E') if side=='W' else None
    if neighbor in twin:
        seams.extend(np.abs(values-twin[neighbor]))
report = {}
for name,arr in {**diffs,'seam_abs':seams}.items():
    a = np.asarray(arr)
    report[name] = dict(samples=len(a), finite=int(np.isfinite(a).sum()), over_1cm=int((np.abs(a)>.01).sum()),
                        min_m=float(np.nanmin(a)),max_m=float(np.nanmax(a)))
print(report)
Path(__file__).with_name(args.trial.name+("-extent.json" if args.inset == .001 else f"-extent-{args.inset}m.json")).write_text(json.dumps(report,indent=2)+"\n")
