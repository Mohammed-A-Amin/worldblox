"""Read delivered walking surfaces at repeat-flight returns, risers and both approaches."""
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

base,trial=map(Path,sys.argv[1:3])
primary="--primary" in sys.argv
seam_only="--seam" in sys.argv
role="primary" if primary else "reference"
root=Path(__file__).parent
selection=json.loads((root/'batch-profiles.json').read_bytes())
fits=json.loads((trial/'flight-profiles.json').read_bytes())
restored="-seamguard-" in trial.name
adjusted="-balanced-" in trial.name
probe_fits=fits
if '-guard-batch-' in trial.name:
    first=trial.with_name(trial.name.replace('-seamguard-','-').replace('-balanced-','-').replace('-guard-batch-','-batch-'))
    probe_fits=json.loads((first/'flight-profiles.json').read_bytes())
meta=json.loads((base/'manifest.json').read_bytes())
g=Grid(meta['bounds_wsen'])
_,sc,_=mapdata.load_map(g,Path('.cache/osm'))
coords=[]; flights={}
for f in sc.features:
    if f.kind!='steps' or f.id not in selection:continue
    ref=np.load(Path('.cache/flight-transfer')/f'{f.id}-{role}.npy')
    row=dict(ref=slice(len(coords),len(coords)+len(ref)),truth=ref[:,2])
    coords.extend(ref[:,:2]);flights[f.id]=row
    if f.id not in probe_fits:continue
    line=f.centerline; length=line.length
    cuts=boundaries(f,probe_fits[f.id])[1:-1]; row['sign']=np.sign(probe_fits[f.id]['rise_m'])
    # A fixed 8 cm span may cross the first intended riser on a short landing.
    start_probe=min(.04,cuts[0]/3) if seam_only else .08
    end_probe=min(.04,(length-cuts[-1])/3) if seam_only else .08
    loc=np.r_[-start_probe,start_probe,length-end_probe,length+end_probe,np.column_stack((cuts-.025,cuts+.025)).ravel()]
    station=np.clip(loc,0,length)
    center=shapely.get_coordinates(shapely.line_interpolate_point(line,station))
    ahead=shapely.get_coordinates(shapely.line_interpolate_point(line,np.minimum(length,station+.01)))
    behind=shapely.get_coordinates(shapely.line_interpolate_point(line,np.maximum(0,station-.01)))
    tangent=ahead-behind;tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    center+=(loc-station)[:,None]*tangent
    normal=tangent[:,::-1]*[-1,1]
    probes=np.concatenate([center+v*f.geometry.area/length*normal for v in np.linspace(-.4,.4,5)])
    row['edge']=slice(len(coords),len(coords)+len(probes));coords.extend(probes)
xy=np.asarray(coords);report={}
for folder in [base,trial]:
    top=np.full(len(xy),np.nan);scene=trimesh.load(folder/'campus.glb',process=False)
    for node in scene.graph.nodes_geometry:
        if not(node.endswith('_ground') or any('_'+s+'_' in node for s in ('concrete','grass','asphalt','brick','gravel','pavers','stone','wood','metal'))):continue
        if '_metal_' in node:continue # rails are above the walking surface
        tr,k=scene.graph[node];m=scene.geometry[k].copy();m.apply_transform(tr);m.apply_translation(meta['assembled_origin_east_up_south_m'])
        lo,hi=m.bounds[:,[0,2]];ix=np.flatnonzero(((xy>=lo)&(xy<=hi)).all(axis=1))
        if len(ix):top[ix]=np.fmax(top[ix],mesh_heights(m,xy[ix]))
    result={}
    approaches={}
    for fid,item in flights.items():
        error=abs(top[item['ref']]-item['truth'])
        valid=np.isfinite(error)
        if not valid.all():raise ValueError(f'Missing walking surface at {fid}')
        r=dict(pairs=len(error),mae_m=float(error.mean()) if len(error) else None)
        if len(error):
            residual=top[item['ref']]-item['truth']
            r['median_bias_m']=float(np.median(residual))
            r['centered_mae_m']=float(np.mean(np.abs(residual-np.median(residual))))
        if 'edge' in item:
            h=top[item['edge']].reshape(5,-1)
            if not np.isfinite(h).all():raise ValueError(f'Missing stair probe at {fid}')
            approaches[fid]=h[:,[0,3]].T.tolist()
            ends=abs(h[:,[1,3]]-h[:,[0,2]])
            rises=(h[:,5::2]-h[:,4::2])*item['sign']
            r.update(rise_probes=rises.size,visible=int((rises>.08).sum()),join_max_m=float(ends.max()),
                     joins_over_20cm=int((ends>.20).sum()))
        result[fid]=r
    report[folder.name]=result
    if primary and folder==trial:
        (folder/"flight-approaches.json").write_text(json.dumps(approaches,indent=2)+"\n")

summary={}
for group,ids in [('selected',list(flights)),('applied',[i for i in flights if i in fits]),('same_23',[i for i in flights if i in probe_fits])]:
    a,b=report.values()
    paired=[i for i in ids if a[i]['pairs']]
    total=sum(a[i]['pairs'] for i in paired)
    score=lambda d:sum(d[i]['mae_m']*d[i]['pairs'] for i in paired)/total
    summary[group]=dict(flights=len(ids),graded=len(paired),pairs=total,mae_m=[score(a),score(b)],
                        improved=sum(a[i]['mae_m']-b[i]['mae_m']>1e-5 for i in paired),
                        worsened=sum(b[i]['mae_m']-a[i]['mae_m']>1e-5 for i in paired))
    if group!='selected':
        for k in ('visible','rise_probes','joins_over_20cm'):
            summary[group][k]=[sum(d[i][k] for i in ids) for d in (a,b)]
if not seam_only and not primary and '-guard-batch-' not in trial.name:
    baseline,candidate=report.values()
    reject=[fid for fid,r in candidate.items() if r.get('joins_over_20cm',0)>baseline[fid].get('joins_over_20cm',0)]
    (root/'batch-join-rejections.json').write_text(json.dumps(reject,indent=2)+'\n')
(root/(('restored-seam-grade.json' if seam_only else 'restored-geometry-grade.json') if restored else ('balanced-seam-grade.json' if adjusted else 'batch-seam-grade.json') if seam_only else 'balanced-primary-grade.json' if primary and adjusted else 'primary-geometry-grade.json' if primary else 'balanced-geometry-grade.json' if adjusted else 'guarded-geometry-grade.json' if '-guard-batch-' in trial.name else 'batch-geometry-grade.json')).write_text(json.dumps(dict(summary=summary,results=report),indent=2,allow_nan=False)+'\n')
print(summary)
