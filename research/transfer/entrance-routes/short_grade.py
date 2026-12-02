"""Probe actual rendered walkway support, step edges, landings and post contacts."""
import json
import sys
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox import mapdata
from returns_fit import extract
from short_flight import boundaries

base,trial=map(Path,sys.argv[1:])
meta=json.loads((base/'manifest.json').read_bytes())
grid=Grid(meta['bounds_wsen'])
_,sc,_=mapdata.load_map(grid,Path('.cache/osm'))
profile=json.loads(Path(__file__).with_name('tread-evidence.json').read_bytes())
f=next(f for f in sc.features if f.kind=='steps' and f.id==profile['way'])
line=f.centerline; width=f.geometry.area/line.length
edges=boundaries(f,profile['short_flight'])
def sample(at,across):
    center=shapely.get_coordinates(shapely.line_interpolate_point(line,np.clip(at,0,line.length)))
    tangent=shapely.get_coordinates(shapely.line_interpolate_point(line,np.clip(np.clip(at,0,line.length)+.01,0,line.length)))-shapely.get_coordinates(shapely.line_interpolate_point(line,np.clip(np.clip(at,0,line.length)-.01,0,line.length)))
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    return center+(at-np.clip(at,0,line.length))[:,None]*tangent+across[:,None]*tangent[:,::-1]*[-1,1]
ends=np.array([-.08,.08,line.length-.08,line.length+.08])
edgeat=np.ravel(np.stack((edges[1:-1]-.025,edges[1:-1]+.025),axis=1))
stations=np.r_[ends,edgeat,np.arange(.025,line.length,.05)]
xy=sample(np.tile(stations,5),np.repeat(np.linspace(-.4,.4,5)*width,len(stations)))
raw=extract(grid,f.geometry,'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018',classes=(0,1,2,8))
at=shapely.line_locate_point(line,shapely.points(raw[:,:2]))
original=np.asarray(profile['baseline_m'])
keep=(raw[:,3]==raw[:,4]) & (shapely.distance(line,shapely.points(raw[:,:2]))<.30*width) & (abs(raw[:,2]-original[np.clip((at*len(original)/line.length).astype(int),0,len(original)-1)])<1)
ref=raw[keep]
allxy=np.vstack([xy,ref[:,:2]])
report={}
for folder in (base,trial):
    scene=trimesh.load(folder/'campus.glb',process=False)
    top=np.full(len(allxy),np.nan);paving=top.copy();rail=[];support_meshes=[]
    for node in scene.graph.nodes_geometry:
        tr,key=scene.graph[node];m=scene.geometry[key].copy();m.apply_transform(tr);m.apply_translation(meta['assembled_origin_east_up_south_m'])
        lo,hi=m.bounds[:,[0,2]]
        if ((allxy.min(axis=0)>hi+.5)|(allxy.max(axis=0)<lo-.5)).any():continue
        if '_metal_' in node:
            # Vertical post centers from connected pieces within the mapped flight.
            for part in m.split(only_watertight=False):
                low,high=part.bounds;center=(low+high)/2
                if high[1]-low[1]>.65 and max((high-low)[[0,2]])<.09 and f.geometry.covers(shapely.Point(center[[0,2]])):
                    rail.append([*center[[0,2]],low[1],high[1]])
            continue
        if not (node.endswith('_ground') or any('_'+mat+'_' in node for mat in ('grass','concrete','brick','asphalt','stone','pavers','gravel'))):continue
        support_meshes.append(m)
        heights=mesh_heights(m,allxy);top=np.fmax(top,heights)
        if '_'+f.material+'_' in node:paving=np.fmax(paving,heights)
    h=top[:len(xy)].reshape(5,-1)
    transitions=abs(h[:,[1,3]]-h[:,[0,2]])
    drops=h[:,4:4+len(edgeat):2]-h[:,5:4+len(edgeat):2]
    err=abs(top[len(xy):]-ref[:,2])
    posts=np.asarray(rail)
    floor=np.fmax.reduce([mesh_heights(m,posts[:,:2]) for m in support_meshes])
    embedded=floor-posts[:,2]
    report[folder.name]=dict(post_ground_overlap_m=embedded.tolist(),post_tops_above_surface_m=(posts[:,3]-floor).tolist(),older_pairs=int(np.isfinite(err).sum()),visible_surface_mae_m=float(np.nanmean(err)),
      landing_max_jump_m=float(np.nanmax(transitions)),landing_jumps_m=transitions.tolist(),drops_m=drops.tolist(),
      visible_drops_over_8cm=int(np.sum(drops>.08)),middle_width_paving_visible=int(np.sum(np.abs(top[:len(xy)]-paving[:len(xy)])<.01)),
      paving_probe_count=len(xy),post_extents=rail)
Path(__file__).with_name('trim-flight-grade.json' if '-trim-' in trial.name else 'endfit-flight-grade.json' if '-endfit-' in trial.name else 'joined-flight-grade.json' if '-joined-' in trial.name else 'short-flight-grade.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print([(k,v['visible_surface_mae_m'],v['visible_drops_over_8cm'],v['landing_max_jump_m'],len(v['post_extents'])) for k,v in report.items()])
