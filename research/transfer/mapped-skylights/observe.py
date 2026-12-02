"""Measure mapped skylight relief against elevations sampled around its perimeter."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

from worldblox.grid import Grid
from worldblox.survey import prepare_survey


def outlines(grid, sources):
    elements = {}
    for url,digest in sources.items():
        raw=(Path('.cache/osm')/(sha256(url.encode()).hexdigest()[:24]+'.json')).read_bytes()
        if sha256(raw).hexdigest()!=digest:
            raise ValueError(url)
        for e in json.loads(raw)['elements']:
            elements[e['type'],e['id']]=e
    for (kind,i),e in elements.items():
        if kind!='way' or e.get('tags',{}).get('window')!='skylight' or e['nodes'][0]!=e['nodes'][-1]:
            continue
        coords=[elements['node',n] for n in e['nodes']]
        poly=Polygon([grid.project(n['lon'],n['lat']) for n in coords])
        if poly.is_valid and grid.polygon.covers(poly):
            yield i,poly,e['tags']


def lattice(poly, spacing=1, phase=.5):
    lo,z,hi,s=poly.bounds
    x,y=np.meshgrid(np.arange(np.floor(lo/spacing)+phase,np.ceil(hi/spacing))*spacing,
                    np.arange(np.floor(z/spacing)+phase,np.ceil(s/spacing))*spacing)
    xy=np.column_stack((x.ravel(),y.ravel()))
    return xy[shapely.contains_xy(poly,*xy.T)]


if __name__=='__main__':
    folder=next(Path('build').glob('berkeley-*entries-distributed-dsm-dem1-post3.584'))
    grid=Grid(json.loads((folder/'manifest.json').read_bytes())['bounds_wsen'])
    survey=prepare_survey(grid,Path('.cache/worldblox'),source='alameda')
    src=json.loads((folder/'sources.json').read_bytes())['map']['responses_sha256']
    report={}
    for fid,p,tags in outlines(grid,src):
        row=dict(area_m2=p.area,tags=tags)
        for label,sample in [('older',survey.reference_surface),('current',survey.surface)]:
            inner=lattice(p.buffer(-.35));band=lattice(p.buffer(2).difference(p.buffer(.5)))
            a,b=sample(*inner.T),sample(*band.T)
            a,b=a[np.isfinite(a)],b[np.isfinite(b)]
            row[label]=dict(inside=len(a),ring=len(b),median_inner=float(np.median(a)),median_ring=float(np.median(b)),
                            upper_inner=float(np.quantile(a,.9)),ring_span=float(np.quantile(b,.8)-np.quantile(b,.2)))
        report[fid]=row
    Path(__file__).with_name('observations.json').write_text(json.dumps(report,indent=2)+'\n')
    for k,v in report.items():
        print(k,[(s,round(v[s]['median_inner']-v[s]['median_ring'],2),round(v[s]['upper_inner']-v[s]['median_ring'],2),v[s]['inside']) for s in ['current','older']])
