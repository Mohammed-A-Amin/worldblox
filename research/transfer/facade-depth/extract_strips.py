"""Build facade-strip coordinates from a mapped perimeter path and two survey datasets."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from worldblox.grid import Grid
from worldblox.mapdata import load_map

sys.path.append(str(Path(__file__).resolve().parent.parent / "return-roofs"))
from returns_fit import extract


def extract_strips(package, feature, path_id, prefix, datasets, inner_depth=3.5):
    if inner_depth<=0:raise ValueError("inner_depth must be positive")
    grid = Grid(json.loads((package/"manifest.json").read_bytes())["bounds_wsen"])
    buildings, scenery, _ = load_map(grid, Path(".cache/osm"), building_passages=True)
    host, = [poly for fid, poly, _ in buildings if fid == feature]
    if path_id == "footprint":
        path = host.exterior
    else:
        path, = [f.centerline for f in scenery.features if f.id == path_id]
    if not path.is_ring:
        raise ValueError("Expected a closed perimeter path.")
    vertices = np.asarray(path.simplify(.2).coords)
    center = vertices[:-1].mean(axis=0)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    for flight, dataset in enumerate(datasets):
        pts = extract(grid, host.boundary.buffer(max(8,inner_depth+1)), dataset, classes=(0,1,2,6,8), point_source_ids=True, intensity=True)
        for wall, (a,b) in enumerate(zip(vertices,vertices[1:])):
            length = np.linalg.norm(b-a)
            d = (b-a)/length
            v = d[::-1]*[-1,1]
            if (path_id == "footprint" and path.is_ccw) or (path_id != "footprint" and v@(a-center)<0):
                v = -v
            if path_id == "footprint":
                a, b = a-3*v, b-3*v
            st, side = (pts[:,:2]-a)@d, (pts[:,:2]-a)@v
            keep = (st>.5)&(st<length-.5)&(side>(3-inner_depth if path_id=="footprint" else -.5))&(side<6)
            np.savez(f"{prefix}-{flight}-{wall}.npz",st=st[keep],side=side[keep],z=pts[keep,2],
                     src=pts[keep,5],intensity=pts[keep,6],a=a,b=b,d=d,v=v)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("feature")
    p.add_argument("path_id")
    p.add_argument("prefix",type=Path)
    p.add_argument("datasets",nargs=2)
    p.add_argument("--inner-depth",type=float,default=3.5,help="Metres inside the mapped footprint to retain")
    a=p.parse_args()
    extract_strips(a.package,a.feature,a.path_id,a.prefix,a.datasets,a.inner_depth)
