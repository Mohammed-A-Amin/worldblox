"""Prepare return planes for every footprint intersecting the frozen campus grid."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from returns_fit import extract, planar_cells
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def process_feature(task):
    bounds, fid, poly, name = task
    grid = Grid(bounds)
    area = poly.intersection(grid.polygon).buffer(-.4)
    out = Path('.cache/return-roofs-campus')
    result = {}
    for role, dataset in [('primary','CA_AlamedaCo_3_2021'),('reference','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        pts = np.empty((0,5)) if area.is_empty else extract(grid,area,dataset)
        cells = planar_cells(pts)
        np.save(out/f'{fid}-{role}.npy',cells)
        result[role] = dict(name=name,returns=len(pts),plane_cells=len(cells),area_m2=poly.area)
    return fid,result


if __name__=='__main__':
    root = next(Path('build').glob('berkeley-*3.584-skylights-hostmask'))
    manifest = json.loads((root/'manifest.json').read_bytes())
    bounds = manifest['bounds_wsen']
    grid = Grid(bounds)
    features,_,_ = load_map(grid,Path('.cache/osm'),building_passages=True)
    ids = {f['id'] for f in manifest['features']}
    tasks = [(bounds,f,p,t.get('name')) for f,p,t in features if f in ids]
    assert len(ids)==len(tasks)
    Path('.cache/return-roofs-campus').mkdir(exist_ok=True)
    report = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fid,data in pool.map(process_feature,tasks):
            report[fid] = data
            if len(report)%20==0:
                print(len(report),len(tasks),flush=True)
    Path(__file__).with_name('campus-coverage.json').write_text(json.dumps(report,indent=2)+'\n')
