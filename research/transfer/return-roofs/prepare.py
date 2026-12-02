import json
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
from returns_fit import extract, planar_cells
from worldblox.grid import Grid
from worldblox.mapdata import load_map

base=next(Path('build').glob('berkeley-*3.584-skylights-hostmask'))
grid=Grid(json.loads((base/'manifest.json').read_bytes())['bounds_wsen'])
features,_,_=load_map(grid,Path('.cache/osm'))
transfer = "--transfer" in sys.argv
pilot = {'Senior Hall','South Hall','North Gate Hall'}
if transfer:
    candidates = [f for f in features if f[2].get('name') not in pilot
                  and grid.polygon.covers(f[1]) and f[1].area >= 25]
    ranked = sorted(candidates,key=lambda f:(f[1].area,f[0]))
    groups = np.array_split(np.arange(len(ranked)),4)
    features = [ranked[i] for group in groups for i in sorted(group,
                key=lambda i:sha256(ranked[i][0].encode()).digest())[:5]]
else:
    features = [f for f in features if f[2].get('name') in pilot]
out=Path('.cache/return-roofs-transfer' if transfer else '.cache/return-roofs')
out.mkdir(exist_ok=True)
report={}
for fid,poly,tags in features:
    report[fid]={}
    for role,flight in [('primary','CA_AlamedaCo_3_2021'),('reference','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        pts=extract(grid,poly.buffer(-.4),flight)
        cells=planar_cells(pts)
        np.save(out/f'{fid}-{role}.npy',cells)
        report[fid][role]=dict(name=tags.get('name'),returns=len(pts),plane_cells=len(cells),
            multi_return_fraction=float(np.mean(pts[:,4]>1)),area_m2=poly.area)
Path(__file__).with_name('transfer-coverage.json' if transfer else 'coverage.json').write_text(json.dumps(report,indent=2)+'\n')
