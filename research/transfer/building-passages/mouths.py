"""Inspect attached pedestrian approaches, including the junction to covered steps."""
import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import LineString

from mesh_checks import occupied, world_meshes
from trial import load_passages, passages
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid

parser = argparse.ArgumentParser()
parser.add_argument("--links", action="store_true")
parser.add_argument("--before", type=Path, default=Path("build/berkeley-passages"))
parser.add_argument("--after", type=Path)
parser.add_argument("--report", type=Path)
args = parser.parse_args()
base = args.before
candidate = args.after or Path("build/berkeley-passage-links" if args.links else "build/berkeley-passage-stairs")
manifest = json.loads((base / "manifest.json").read_text())
grid = Grid(manifest["bounds_wsen"])
origin = np.array(manifest["assembled_origin_east_up_south_m"])
_, scenery, sources = load_passages(grid, Path(".cache/osm"), include_steps=True)
ways = {}
for url, digest in sources["responses_sha256"].items():
    raw = (Path(".cache/osm") / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    ways.update({e["id"]: e["nodes"] for e in json.loads(raw)["elements"] if e["type"] == "way"})
scenes = [world_meshes(folder) for folder in (base, candidate)]
terrain = trimesh.util.concatenate([m for n,m in scenes[0].items() if n.endswith("_ground")])
rows, cameras = [], []
for f in passages:
    ids = ways[int(f.id[1:])]
    for end, node in ((0, ids[0]), (-1, ids[-1])):
        inside = list(f.centerline.coords)
        if end == 0:
            inside.reverse()
        mouth = np.array(inside[-1])
        if not (0 <= mouth[0] <= grid.width and 0 <= mouth[1] <= grid.height):
            rows.append(dict(passage=f.id, node=node, status="outside selection"))
            continue
        start_count = len(rows)
        for g in scenery.features:
            if g.id == f.id or g.kind not in ("road","steps") or g.tags.get("highway") not in {"footway","steps","path","pedestrian"}:
                continue
            refs = ways[int(g.id[1:])]
            if node not in refs:
                continue
            idx = refs.index(node)
            for seq in (list(g.centerline.coords)[idx:], list(g.centerline.coords)[:idx+1][::-1]):
                if len(seq) < 2:
                    continue
                approach = LineString(seq)
                passage = LineString(inside[::-1])
                # Positive distance runs outward along the connected approach.
                stations = np.arange(-1.5, min(approach.length, 1.5)+.001,.05)
                def coord(st):
                    line = approach if st >= 0 else passage
                    return np.array(line.interpolate(abs(st)).coords[0])
                xy = np.array([coord(s) for s in stations])
                tangent = np.gradient(xy,axis=0)
                tangent /= np.linalg.norm(tangent,axis=1)[:,None]
                lateral = np.column_stack((-tangent[:,1],tangent[:,0]))
                xy = np.concatenate([xy + lateral*offset for offset in (0,-.35,.35)]) - origin[[0,2]]
                floor = mesh_heights(terrain,xy)
                good = np.isfinite(floor)
                xyz = np.column_stack((xy[good,0],floor[good],xy[good,1]))
                row = dict(passage=f.id, approach=g.id, node=node, kind=g.kind, probes_per_height=len(xyz), ungraded=int((~good).sum()))
                for height in (.6,1.6,2.2):
                    body = xyz + [0,height,0]
                    hits = [occupied(scene,body) for scene in scenes]
                    row[str(height)] = [int(v.sum()) for v in hits]
                rows.append(row)
                if g.kind == "steps" and len(stations)>15:
                    eye_xy = coord(min(1.4,approach.length)) - origin[[0,2]]
                    target_xy = coord(-1.4) - origin[[0,2]]
                    y=mesh_heights(terrain,np.array([eye_xy,target_xy]))+1.6
                    cameras.append(dict(name=g.id,eye=[eye_xy[0],y[0],eye_xy[1]],target=[target_xy[0],y[1],target_xy[1]]))
        if len(rows) == start_count:
            rows.append(dict(passage=f.id,node=node,status="no attached pedestrian way on graded layers"))
write_json(args.report or Path(__file__).with_name("mouths-links.json" if args.links else "mouths.json"),rows)
if cameras:
    write_json(candidate/"cameras.json", cameras)
print([(r["passage"],r.get("approach"),r.get("1.6")) for r in rows])
