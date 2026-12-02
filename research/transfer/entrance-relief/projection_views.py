"""Select external pedestrian paths around the largest reconstructed surface at each site."""
import json
from pathlib import Path
import numpy as np
from shapely.geometry import Point
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('build/campus-surveyed-projections')
m=json.loads((root/'manifest.json').read_bytes())
origin=np.array(m['assembled_origin_east_up_south_m'])
grid=Grid(m['bounds_wsen']);_,scene,_=load_map(grid,Path('.cache/osm'))
survey=prepare_survey(grid,Path('.cache/worldblox'))
rows=json.loads(Path('research/transfer/entrance-relief/projection-patches.json').read_bytes())
if len(sys.argv)>2:rows=[r for r in json.loads(Path(sys.argv[2]).read_bytes()) if r['installed']]
records=[]
for name in sorted({r['name'] for r in rows}):
    r=max((r for r in rows if r['name']==name),key=lambda x:x['area_m2'])
    verts=np.load((Path(sys.argv[3]) if len(sys.argv)>3 else Path('build/wall-projection-transfer'))/(r['key']+'.npz'))['vertices']
    targets=verts[np.linspace(0,len(verts)-1,min(28,len(verts))).astype(int)][:,[0,2,1]]-origin
    pt=Point(verts[:,:2].mean(axis=0));eyes=[]
    for i in scene.index.query(pt.buffer(65),predicate='intersects'):
        f=scene.features[i]
        if f.kind!='road' or f.tags.get('highway') not in ('footway','pedestrian','path'):continue
        for d in np.arange(.5,f.centerline.length,5):
            p=f.centerline.interpolate(d)
            if 8<pt.distance(p)<65:
                x,z=p.coords[0];eyes.append((np.array([x,survey.ground(x,z)+1.65,z])-origin).tolist())
    records.append(dict(name=name,node=r['owner']+'_'+r['key'],cameras=eyes,targets=targets.tolist()))
(root/'route-cameras.json').write_text(json.dumps(records))
