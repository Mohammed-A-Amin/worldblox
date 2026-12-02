"""Compare ground returns in a doorway's local frame across two survey epochs."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Point
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'return-roofs'))
from returns_fit import extract


def measurements(door, cloud, ids):
    points = cloud[ids, :3]
    delta = points[:, :2] - door.origin
    along, outward = delta @ door.axis, delta @ door.normal
    inside = (abs(along) <= door.width*.5+.25) & (outward >= .05) & (outward <= 1.55)
    along, outward, z = along[inside], outward[inside], points[inside,2]
    report = dict(returns=len(z))
    # Four quadrants provide support in both axes; unbalanced extrapolations cannot set a sill.
    quadrants = [(along*side > .10) & ((outward-.80)*reach > .10)
                 for side in (-1,1) for reach in (-1,1)]
    if not all(q.sum()>=2 for q in quadrants):return report
    a = np.column_stack((along,outward-.08,np.ones(len(z))))
    model = np.linalg.lstsq(a,z,rcond=None)[0]
    for _ in range(3):
        residual = z-a@model
        keep = abs(residual-np.median(residual)) <= max(.045,2.5*np.median(abs(residual-np.median(residual))))
        if not all((q & keep).sum()>=2 for q in quadrants):return report
        model=np.linalg.lstsq(a[keep],z[keep],rcond=None)[0]
    p90=float(np.quantile(abs(z-a@model),.9))
    if p90<=.08:
        report.update(sill_m=float(model[2]),side_slope=float(model[0]),out_slope=float(model[1]),p90_residual_m=p90)
    return report


def run():
    grid=Grid()
    _,scenery,_=load_map(grid,Path('.cache/osm'))
    rows=json.loads((HERE/'low-paving-cli-contacts.json').read_bytes())['rows']
    doors={d.node:d for group in scenery.entrances.values() for d in group}
    region=shapely.union_all([Point(doors[r['node']].origin).buffer(3) for r in rows])
    for key,dataset in [('new','CA_AlamedaCo_3_2021'),('older','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        points=extract(grid,region,dataset,classes=(2,))
        tree=cKDTree(points[:,:2])
        for row in rows:
            door=doors[row['node']]
            row[key]=measurements(door,points,tree.query_ball_point(door.origin,3))
    return rows

if __name__=='__main__':print(json.dumps(run(),indent=2))
