"""Measure level tread exposure in the assembled campus ground and paved geometry."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _stair_count, load_map


def survey(package):
    m = json.loads((package/"manifest.json").read_bytes())
    grid = Grid(m["bounds_wsen"])
    _, scenery, src = load_map(grid,Path(".cache/osm"))
    assert src["responses_sha256"] == json.loads((package/"sources.json").read_bytes())["map"]["responses_sha256"]
    scene = trimesh.load_scene(package/"campus.glb",process=False)
    origin = np.asarray(m["assembled_origin_east_up_south_m"])
    samples = []
    records = []
    for f in scenery.features:
        if f.kind != "steps" or not grid.polygon.covers(f.geometry) or f.tags.get("level","0") != "0":
            continue
        line = f.centerline
        n = _stair_count(f)
        ds = (np.arange(n)[:,None] + [0.2,0.5,0.8]).ravel()*line.length/n
        def points(stations):
            return shapely.get_coordinates(shapely.line_interpolate_point(line,stations))
        xy = points(ds)
        vec = points(np.minimum(ds+.02,line.length)) - points(np.maximum(ds-.02,0))
        cross = vec[:,::-1]*[-1,1] / np.maximum(np.linalg.norm(vec,axis=1)[:,None],1e-9)
        width = f.geometry.area/line.length
        xys = np.stack([xy + offset*width*cross for offset in [-.28,0,.28]])
        samples.append(xys.reshape(-1,2))
        records.append(dict(feature=f.id,name=f.tags.get("name"),mapped_count=f.tags.get("step_count"),
                            count=n,width_m=width,length_m=line.length))
    xy = np.concatenate(samples)
    z = np.full(len(xy),np.nan)
    for tile in grid.tiles():
        ix = np.where(shapely.intersects_xy(tile.polygon,*xy.T))[0]
        if not len(ix):
            continue
        nodes = [n for n in scene.graph.nodes_geometry if n.startswith(tile.key+"_") and
                 re.search(r"_(ground|(pavers|asphalt|wood|gravel|concrete|brick|stone)_\d+)$",n)]
        z[ix] = mesh_heights(_world_mesh(scene,nodes,origin),xy[ix])
    start = 0
    for r in records:
        end = start+r["count"]*9
        h = z[start:end].reshape(3,-1,3)
        start = end
        run = np.ptp(h,axis=-1)
        r.update(sampled=int(np.isfinite(run).sum()), level=int((run<.015).sum()),
                 above5cm=int((run>.05).sum()), range_p90_m=float(np.nanquantile(run,.90)),
                 rise_m=float(h[1,-1,1]-h[1,0,1]))
    return records


if __name__ == "__main__":
    print(json.dumps(survey(Path(sys.argv[1])),indent=2))
