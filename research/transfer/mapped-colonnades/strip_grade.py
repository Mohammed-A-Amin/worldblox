"""Refit after omitting each construction-flight point-source ID; check omitted pier positions."""
import argparse
import json
from pathlib import Path
import numpy as np
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from returns_fit import extract
from dem import DEMSurvey
from colonnade import fit


def grade(folder):
    m=json.loads((folder/'manifest.json').read_bytes())
    g=Grid(m['bounds_wsen'])
    hosts,scenery,_=load_map(g,Path('.cache/osm'))
    survey=DEMSurvey(prepare_survey(g,Path('.cache/worldblox'),source='global'),g,'usgs')
    dataset=json.loads((folder/'sources.json').read_bytes())['survey']['surface']['dataset']
    results=[]
    for f in m['features']:
        for piece in f['pieces']:
            r=piece.get('mapped_colonnade')
            if not r:continue
            route=next(w for w in scenery.features if w.id==r['way'])
            poly=next(p for fid,p,_ in hosts if fid==f['id'])
            raw=extract(g,route.centerline.buffer(4),dataset,point_source_ids=True)
            for group in np.unique(raw[:,5]):
                hold=raw[:,5]==group
                result=fit(g,route,poly,survey,points=raw[~hold])
                row=dict(group=int(group),fit=bool(result))
                results.append(row)
                if not result:continue
                test=raw[hold];uv=(test[:,:2]-r['start'])@np.array(r['basis'])
                selected=(uv[:,0]>0)&(uv[:,0]<result['length_m'])&(uv[:,1]>.2)&(uv[:,1]<result['edge_m']+.5)
                selected&=(test[:,2]>result['floor_m']+1)&(test[:,2]<result['soffit_m']-.5)
                pts=uv[selected]
                ranges=np.array(result['piers'])
                hits=(pts[:,0,None]>=ranges[:,0]) & (pts[:,0,None]<=ranges[:,1])
                row.update(piers=len(ranges),returns=len(pts),in_predicted_spans=int(hits.any(axis=1).sum()),
                           piers_with_returns=int(hits.any(axis=0).sum()),
                           facade_fraction_in_spans=float(sum(ranges[:,1]-ranges[:,0])/result['length_m']))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('export',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(grade(a.export),indent=2)+'\n')
