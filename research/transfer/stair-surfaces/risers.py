"""Cast horizontal rays from the lower tread across each mapped riser boundary."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from tread_profile import fit


def evaluate(base, data):
    m = json.loads((base/"manifest.json").read_bytes()); g = Grid(m["bounds_wsen"])
    src = json.loads((base/"sources.json").read_bytes())["stair_profile_trial"]
    _,sc,_ = load_map(g,Path(".cache/osm"))
    scene = trimesh.load_scene(base/"campus.glb",process=False)
    out = {}
    for row in data:
        if row["feature"] not in src:
            continue
        f = next(f for f in sc.features if f.id == row["feature"] and f.kind=="steps")
        tiles = [t.key for t in g.tiles() if t.polygon.intersects(f.geometry)]
        nodes = [n for n in scene.graph.nodes_geometry if n[:7] in tiles and n.rsplit("_",2)[-2]==f.material]
        mesh = _world_mesh(scene,nodes,np.asarray(m["assembled_origin_east_up_south_m"]))
        h = fit(row)
        owned = src[f.id]["matched"]
        starts = []
        dirs = []
        diffs = []
        for i,dh in enumerate(np.diff(h)):
            if i not in owned or i+1 not in owned or abs(dh)<.04:
                continue
            mid = (i+1)*f.centerline.length/len(h)
            a,b = shapely.get_coordinates(shapely.line_interpolate_point(f.centerline,[mid-.08,mid+.08]))
            if dh<0:
                a,b = b,a
            unit = (b-a)/np.linalg.norm(b-a)
            for shift in (-.24,0,.24):
                pt = a + shift*row["width_m"]*unit[::-1]*[-1,1]
                for frac in (.1,.35,.65,.9):
                    starts.append([pt[0],min(h[i:i+2])+frac*abs(dh),pt[1]])
                    dirs.append([unit[0],0,unit[1]])
            diffs.append(abs(dh))
        starts = np.asarray(starts)
        hits,ids,_ = mesh.ray.intersects_location(starts,np.array(dirs),multiple_hits=False)
        ok = np.linalg.norm(hits-starts[ids],axis=1)<.15
        out[f.id] = dict(boundaries=len(diffs),largest_rise_m=max(diffs),samples=len(starts),
                         hits_near_boundary=int(ok.sum()))
    return out


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_bytes())
    print(json.dumps({p.name:evaluate(p,data) for p in map(Path,sys.argv[2:])},indent=2))
