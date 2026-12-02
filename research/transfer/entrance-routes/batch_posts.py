"""Check contacts beneath exported vertical rail posts inside fitted stair footprints."""
import json
import sys
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox import mapdata
from worldblox.grid import Grid
from worldblox.experiment import mesh_heights

folder=Path(sys.argv[1])
fits=json.loads((folder/'flight-profiles.json').read_bytes()); fits.pop('w407995244',None)
meta=json.loads((folder/'manifest.json').read_bytes())
g=Grid(meta['bounds_wsen']);_,sc,_=mapdata.load_map(g,Path('.cache/osm'))
features=[f for f in sc.features if f.kind=='steps' and f.id in fits and mapdata._handrail_sides(f.tags)]
index=shapely.STRtree([f.geometry for f in features])
scene=trimesh.load(folder/'campus.glb',process=False)
supports=[];posts=[]
for n in scene.graph.nodes_geometry:
    tr,k=scene.graph[n];m=scene.geometry[k].copy();m.apply_transform(tr);m.apply_translation(meta['assembled_origin_east_up_south_m'])
    lo,hi=m.bounds[:,[0,2]]
    if not len(index.query(shapely.box(*lo,*hi))):continue
    if '_metal_' in n:
        for part in m.split(only_watertight=False):
            low,high=part.bounds;c=(low+high)/2
            if high[1]-low[1]<.65 or max((high-low)[[0,2]])>=.09:continue
            hits=index.query(shapely.Point(c[[0,2]]),predicate='intersects')
            if len(hits):
                posts.append((c[0],c[2],low[1],features[hits[0]].id))
    elif n.endswith('_ground') or any('_'+s+'_' in n for s in ('concrete','asphalt','brick','stone','grass','pavers','gravel','wood')):
        supports.append(m)
xy=np.array([p[:2] for p in posts]);surface=np.full(len(xy),np.nan)
for m in supports:
    lo,hi=m.bounds[:,[0,2]];ix=np.flatnonzero(((xy>=lo)&(xy<=hi)).all(axis=1))
    if len(ix):surface[ix]=np.fmax(surface[ix],mesh_heights(m,xy[ix]))
clearance=np.array([p[2] for p in posts])-surface
assert np.isfinite(clearance).all()
summary=dict(rail_tagged_flights=len(features),flights_with_detected_posts=len({p[-1] for p in posts}),
             posts=len(posts),within_or_below_surface=int(np.sum(clearance<=.01)),max_clearance_m=float(clearance.max()),
             floating=[dict(id=p[-1],east_south_m=p[:2],clearance_m=float(h)) for p,h in zip(posts,clearance) if h>.01])
Path(__file__).with_name('restored-posts.json' if '-seamguard-' in folder.name else 'batch-posts.json').write_text(json.dumps(summary,indent=2)+'\n')
print({k:v for k,v in summary.items() if k!='floating'})
