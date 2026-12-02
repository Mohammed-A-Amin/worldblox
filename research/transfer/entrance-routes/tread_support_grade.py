"""Intersect the exported pavement undersides and terrain below both sides of each tread."""
import json
import sys
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox import mapdata
from worldblox.grid import Grid
from worldblox.experiment import mesh_heights
from short_flight import boundaries

base,trial=map(Path,sys.argv[1:])
root=Path(__file__).parent
evidence=json.loads((root/'stair-support-evidence.json').read_bytes())
meta=json.loads((base/'manifest.json').read_bytes())
grid=Grid(meta['bounds_wsen']);_,sc,_=mapdata.load_map(grid,Path('.cache/osm'))
profiles=json.loads((trial/'flight-profiles.json').read_bytes())
positions=[];ids=[];materials=[]
for f in sc.features:
    if f.kind!='steps' or not grid.polygon.covers(f.geometry) or f.centerline.length<1:continue
    line=f.centerline
    edges=boundaries(f,profiles[f.id]) if f.id in profiles else np.linspace(0,line.length,mapdata._stair_count(f)+1)
    at=(edges[:-1]+edges[1:])/2
    c=shapely.get_coordinates(shapely.line_interpolate_point(line,at))
    tangent=shapely.get_coordinates(shapely.line_interpolate_point(line,at+.05))-shapely.get_coordinates(shapely.line_interpolate_point(line,np.maximum(0,at-.05)))
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    for side in [-.44,0,.44]:
        positions.extend(c+tangent[:,::-1]*[-1,1]*side*f.geometry.area/line.length)
        ids.extend([f.id]*len(c));materials.extend([f.material]*len(c))
xy=np.array(positions);ids=np.array(ids);materials=np.array(materials)
eligible=np.isin(ids,[k for k,v in evidence.items() if v['eligible']])
results=[]
voids=[]
for folder in (base,trial):
    scene=trimesh.load(folder/'campus.glb',process=False)
    ground=np.full(len(xy),np.nan);top=ground.copy();bottom=ground.copy()
    crossings={}
    for node in scene.graph.nodes_geometry:
        land=node.endswith('_ground')
        mat=node.rsplit('_',2)[-2] if '_' in node else ''
        if not land and mat not in materials:continue
        tr,key=scene.graph[node];mesh=scene.geometry[key].copy();mesh.apply_transform(tr);mesh.apply_translation(meta['assembled_origin_east_up_south_m'])
        lo,hi=mesh.bounds[:,[0,2]]
        test=((xy>=lo)&(xy<=hi)).all(axis=1)
        if not land:test &= materials==mat
        ix=np.flatnonzero(test)
        if not len(ix):continue
        if land:
            ground[ix]=np.fmax(ground[ix],mesh_heights(mesh,xy[ix]))
            continue
        rays=np.column_stack((xy[ix,0],np.full(len(ix),mesh.bounds[1,1]+1),xy[ix,1]))
        hits,r,face=mesh.ray.intersects_location(rays,np.tile([0,-1,0],(len(ix),1)),multiple_hits=True)
        h=hits[:,1];normal=mesh.face_normals[face,1]
        for point,height,ny in zip(ix[r],h,normal):
            if abs(ny)>.01 and eligible[point]:
                crossings.setdefault(point,[]).append((height,int(np.sign(ny))))
        np.fmax.at(top,ix[r[normal>.01]],h[normal>.01])
        # Highest downward face can be a separate overlapping slab. Treat this as a conservative gap indicator.
        np.fmax.at(bottom,ix[r[normal<-.01]],h[normal<-.01])
    gaps=np.full(len(xy),np.nan)
    for point,events in crossings.items():
        if not np.isfinite(ground[point]):continue
        # Sweep down from above the pavement, combining coincident signed crossings.
        levels={}
        for height,sign in events:
            height=round(float(height),4)
            levels[height]=levels.get(height,0)+sign
        count=0
        prev=max(levels)
        air=0.
        for height in sorted(levels,reverse=True):
            if count==0:
                air+=max(0.,prev-max(height,ground[point]))
            count+=levels[height]
            prev=height
        if count==0:air+=max(0.,prev-ground[point])
        gaps[point]=air
    voids.append(gaps)
    results.append((ground,top,bottom))
a,b=results
report={}
for label,sel in [('eligible',eligible),('others',~eligible)]:
    valid=sel & np.isfinite(sum(a)+sum(b))
    clear=[v[2][valid]-v[0][valid] for v in (a,b)]
    report[label]=dict(paired=int(valid.sum()),unsupported_over_5cm=[int((c>.05).sum()) for c in clear],
        unsupported_over_20cm=[int((c>.20).sum()) for c in clear],max_clearance_m=[float(c.max()) for c in clear],
        top_changes_over_1mm=int((abs(a[1][valid]-b[1][valid])>.001).sum()),
        improved_flights=len(set(ids[valid][clear[0]-clear[1]>.05])),
        remaining_flights=sorted(set(ids[valid][clear[1]>.05])))
valid=np.isfinite(voids[0]+voids[1])
report["air_between_pavement_and_ground"]=dict(pairs=int(valid.sum()),over_5cm=[int((a[valid]>.05).sum()) for a in voids],over_20cm=[int((a[valid]>.2).sum()) for a in voids],
    max_m=[float(a[valid].max()) for a in voids],remaining=[dict(id=str(ids[i]),xy=xy[i].tolist(),air_m=float(voids[1][i])) for i in np.flatnonzero(valid & (voids[1]>.05))])
(root/('junction-support-grade.json' if '-junctions-' in trial.name else 'cut-support-grade.json' if '-cutbase-' in trial.name else 'tread-support-grade.json')).write_text(json.dumps(report,indent=2)+'\n')
print({k:{key:v for key,v in d.items() if key!='remaining_flights'} for k,d in report.items()})
