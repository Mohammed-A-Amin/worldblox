"""Fit and check grouped native creek-tree crowns against two public aerial flights."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.ndimage import gaussian_filter1d
import shapely
from shapely import MultiPoint
import trimesh

from audit_native_routes import read_levels
from audit_native_walls import read_manifest
from benchmark_native import load_place, geometry_columns, once
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey, PRIMARY, REFERENCE
from worldblox.terrain_fit import raster_centers

here=Path(__file__).resolve().parent
build=here.parents[2]/'ground-photo-campus-v21-verified'
place=once(build)
manifest=read_manifest(build); origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
grid=Grid(manifest['bounds_wsen'])
meta,_,blobs,_,_=load_place(place); native={(i['node'],i['chunk']):i for i in meta['meshes']}
stock=json.loads((here/'stock-tree-components.json').read_text()); trees=stock['trees']
centers=np.asarray([t['stem']['xy'] for t in trees])
other=[x for x in stock.get('all_packed_stems',[]) if min(np.linalg.norm(centers-x,axis=1))>.025]
ownership=cKDTree(np.vstack([centers,np.asarray(other).reshape(-1,2)]))
primary=np.load(here/(PRIMARY+'.npy')); older=np.load(here/(REFERENCE+'.npy'))
primary=primary[primary[:,0].argsort()]; older=older[older[:,0].argsort()]
_, scenery, _=load_map(grid,Path('.cache/osm'),building_passages=True)
paths=shapely.union_all([f.geometry for f in scenery.features if f.kind in {'road','steps','bridge'}
                         and f.geometry.intersects(shapely.box(543,323,850,575))])
survey=prepare_survey(grid,Path('.cache/worldblox'),source='alameda',imagery=True)

def packed_mesh(info):
    item=native[(info['node'],info['chunk'])]
    corners=(geometry_columns(item,blobs[item['key']])[0].astype(float)+item['center'])*.28+origin
    xyz=corners[info['faces']].reshape(-1,3)
    return trimesh.Trimesh(xyz,np.arange(len(xyz)).reshape(-1,3),process=False)

def aggregate(points, step):
    cloud=np.floor(points[:,:2]/step).astype(int)
    keys, inv, count=np.unique(cloud,axis=0,return_inverse=True,return_counts=True)
    ordered=np.lexsort((-points[:,2],inv)); groups=np.r_[0,count.cumsum()]
    cap=np.array([np.median(points[ordered[a:min(b,a+3)],2]) for a,b in zip(groups[:-1],groups[1:])])
    return (keys+.5)*step,cap,count

def tube(positions,radii,seed):
    body=np.asarray(positions); rr=np.asarray(radii)
    n=12; angle=np.arange(n)*2*np.pi/n
    tangents=np.gradient(body,axis=0)
    tangents/=np.linalg.norm(tangents,axis=1)[:,None]
    alignment=np.max(abs(tangents),axis=0)
    reference=np.eye(3)[int(alignment.argmin())]
    axes=reference-tangents*(tangents@reference)[:,None]
    axes/=np.linalg.norm(axes,axis=1)[:,None]
    other=np.cross(axes,tangents)
    circumference=np.cos(angle)[None,:,None]*axes[:,None,:]+np.sin(angle)[None,:,None]*other[:,None,:]
    vertices=(body[:,None,:]+rr[:,None,None]*circumference).reshape(-1,3)
    faces=[]
    for j in range(len(body)-1):
        e=j*n; k=e+n
        for i in range(n):
            a=(i+1)%n
            faces.extend(((e+i,e+a,k+i),(e+a,k+a,k+i)))
    for q in range(1,n-1):
        faces.extend(((0,q+1,q),((len(body)-1)*n,(len(body)-1)*n+q,(len(body)-1)*n+q+1)))
    mesh=trimesh.Trimesh(vertices,faces,process=False); mesh.fix_normals()
    rng=np.random.default_rng(seed)
    rings=np.repeat(np.asarray([91,75,56])[None],len(vertices),axis=0)+rng.integers(-12,10,(len(vertices),1))
    rings[::4]-=7
    mesh.visual.vertex_colors=np.c_[rings,np.full(len(vertices),255)].astype('u1')
    return mesh

def fit_crown(xy,z,outline,raw,tree_index,base):
    n=36;phase=np.arange(n)*2*np.pi/n
    d=np.c_[np.cos(phase),np.sin(phase)]
    center=np.array(outline.centroid.coords[0]); extent=[]
    for axis in d:
        section=outline.intersection(shapely.LineString([center,center+axis*18]))
        extent.append(np.linalg.norm(shapely.get_coordinates(section)-center,axis=1).max())
    hull=center+np.asarray(extent)[:,None]*d
    smoothed=shapely.Polygon(hull).convex_hull
    hull=np.asarray(smoothed.exterior.coords)[:-1]
    n=len(hull)
    phase=np.arctan2(hull[:,1]-center[1],hull[:,0]-center[0])
    interior=shapely.contains_xy(smoothed.buffer(-.015),*xy.T)
    xy=xy[interior];z=z[interior]
    if len(xy)<14:
        return None
    samples=np.vstack([xy,hull])
    low=raw[(raw[:,2]>base+3.) & (raw[:,2]<np.quantile(z,.78))]
    if len(low)<60:
        return None
    hs=cKDTree(xy); dis,ix=hs.query(hull,k=4)
    cap=np.average(z[ix],weights=1/np.maximum(dis,.27)**1.7,axis=1)-.22
    cap=np.r_[z,cap]
    # Independent low returns set the lower envelope. End rings taper between the measured layers.
    low_ring=[]; bottom=[]
    angles=np.arctan2(low[:,1]-center[1],low[:,0]-center[0])
    median_lo=float(np.quantile(low[:,2],.29))
    for angle in phase:
        mask=np.cos(angles-angle)>.83
        bottom.append(float(np.quantile(low[mask,2],.23)) if mask.sum()>12 else median_lo)
    bottom=gaussian_filter1d(np.asarray(bottom),1.7,mode='wrap')
    split=len(xy); 
    # Triangulated upper envelope follows the 2021 point-return heights at observed cells.
    triangles=Delaunay(samples).simplices
    faces=[tuple(a) for a in triangles]
    coords=np.c_[samples[:,0],cap,samples[:,1]].tolist(); prior=np.arange(split,split+n)
    for scale,ratio in ((.95,.36),(.80,.70),(.57,.91),(.30,1.)):
        lower=center+(hull-center)*scale
        yy=cap[split:]*(1-ratio)+bottom*ratio
        new=np.arange(len(coords),len(coords)+n)
        coords.extend(np.c_[lower[:,0],yy,lower[:,1]])
        faces.extend(zip(prior,np.roll(prior,-1),new))
        faces.extend(zip(new,np.roll(prior,-1),np.roll(new,-1)))
        prior=new
    tip=len(coords);coords.append([center[0],float(np.median(bottom)),center[1]])
    faces.extend(zip(prior,np.roll(prior,-1),np.full(n,tip)))
    crown=trimesh.Trimesh(coords,faces,process=False);crown.fix_normals()
    # Source image color describes the leafy surface. Ground photos support the darker undersides.
    ref=survey.color(*crown.vertices[:,[0,2]].T).astype(float)
    rng=np.random.default_rng(74+tree_index)
    amplitude=(crown.vertices[:,1]-crown.vertices[:,1].min())/np.ptp(crown.vertices[:,1])
    color=.66*np.asarray([63,91,53])+.34*ref
    color+=rng.uniform(-8,9,(len(coords),1))+24*(amplitude[:,None]-.6)
    crown.visual.vertex_colors=np.c_[color.clip(0,255),np.full(len(coords),255)].astype('u1')
    if not crown.is_volume:
        return None
    return crown,hull,cap[split:],bottom,smoothed

def bounds(cloud,ranges):
    i,j=np.searchsorted(cloud[:,0],ranges[[0,2]])
    sl=cloud[i:j]
    return sl[(sl[:,1]>=ranges[1])&(sl[:,1]<=ranges[3])]

def grade(z1,z2,obs):
    ok=np.isfinite(z1)&np.isfinite(z2)
    return ok,int(ok.sum()),float(np.mean(abs(z1[ok]-obs[ok]))) if ok.any() else None,float(np.mean(abs(z2[ok]-obs[ok]))) if ok.any() else None

def existing_branches(stem,crown,nodes):
    points=stem['xy']
    matches=[key for key in nodes if key.startswith(stem['node'][:7]+'_branches')]
    return matches

crown_ledger=[]
scene=trimesh.Scene(); rejected={}
for k,t in enumerate(trees):
    stem=t['stem']; old=t['crown']; center=np.asarray(stem['xy']); base=float(stem['lo'][1])
    h=old['hi'][1]-base; old_mesh=packed_mesh(old)
    we=shapely.Point(center)
    # These twelve stems line the visible Grinnell approach east and around the bridge.
    e,s=center
    if not ((553<e<738 and 462<s<565) or (707<e<846 and 335<s<552)):
        continue
    if 770<e<820 and 295<s<360:
        continue
    radius=min(8.6,max(4.4,old_mesh.extents[[0,2]].min()*.56))
    filter_box=np.r_[center-radius,center+radius]
    new=bounds(primary,filter_box); ref=bounds(older,filter_box)
    def assigned(cloud):
        distance,ids=ownership.query(cloud[:,:2])
        return cloud[(distance<=radius)&(ids==k)&(cloud[:,2]>base+max(3.,h*.24))&
                     (cloud[:,2]<base+h+4.5)&np.isin(cloud[:,3],(1,3,4,5))]
    raw=assigned(new); independent=assigned(ref)
    xy,z,count=aggregate(raw,1.3); xy0,z0,count0=aggregate(independent,1.3)
    if len(xy)<25 or len(xy0)<16:
        rejected[k]='sparse dual returns'; continue
    ndvi=survey.color(*xy.T)[:,0].astype(float); nir=survey.nir(*xy.T).astype(float)
    mutual=cKDTree(xy0).query(xy)[0] < 1.65
    keep=(count>=8)&mutual&(nir-ndvi>=.105*(nir+ndvi))
    xy=xy[keep];z=z[keep]
    if len(xy)<22:
        rejected[k]='sparse imagery-supported crown returns'; continue
    outline=MultiPoint(xy).convex_hull.buffer(.26,quad_segs=5)
    if not outline.buffer(.7).covers(we) or outline.area<24:
        rejected[k]='canopy cannot be resolved with this mapped stem'; continue
    lifted=fit_crown(xy,z,outline,raw,k,base)
    if lifted is None:
        rejected[k]='could not close the observed crown'; continue
    crown,hull,top,bottom,cover=lifted
    valid=shapely.contains_xy(cover.buffer(-.28),*xy0.T)
    xy0,z0=xy0[valid],z0[valid]
    before=mesh_heights(old_mesh,xy0);after=mesh_heights(crown,xy0)
    common,n,e0,e1=grade(before,after,z0)
    valid_columns=np.isfinite(after)
    if n<18 or e1>e0*.91 or n<.75*len(xy0):
        rejected[k]=f'older-flight score {(n,e0,e1)}'; continue
    # Keep the trunk base fixed. Ancillary branches connect to mapped lower crown sectors.
    trunk_r=np.ptp(packed_mesh(stem).vertices,axis=0)[[0,2]].mean()*.5
    lower=max(3.,min(float(np.quantile(bottom,.35))-base,h*.64))
    xy_shift=np.asarray(cover.centroid.coords[0])-center
    top_trunk=center+.53*xy_shift
    reach=min(h*.91,float(np.quantile(top,.32))-base)
    slope=xy_shift*.23
    guide=[[center[0],base-.04,center[1]],[center[0],base+1.2,center[1]],
           [center[0]+slope[0],base+max(2.,lower*.70),center[1]+slope[1]],
           [top_trunk[0],base+reach,top_trunk[1]]]
    new_bark=[tube(guide,[trunk_r,trunk_r*.78,trunk_r*.54,trunk_r*.18],100+k)]
    for j,angle in enumerate(np.linspace(0,len(hull),6,endpoint=False,dtype=int)):
        point=hull[angle]
        target=center+.70*(point-center)
        elbow=center+.42*(point-center)+slope*.55
        branch_start=max(base+3.1,float(bottom[angle])-.18*h)
        branch_end=float(bottom[angle])+.08*h
        new_bark.append(tube([[center[0]+slope[0],branch_start,center[1]+slope[1]],
                              [elbow[0],.45*branch_start+.55*branch_end,elbow[1]],
                              [target[0],branch_end,target[1]]],
                             [trunk_r*.38,trunk_r*.18,trunk_r*.05],300+k+j))
    branches=trimesh.util.concatenate(new_bark)
    swept=raster_centers(cover.buffer(.25).bounds,.53,(.265,.265))
    swept=swept[shapely.intersects_xy(paths,*swept.T)]
    clearance=None
    if len(swept):
        # Survey surface is not used as walking grade under a canopy.
        grade_floor=survey.ground(*swept.T)
        wood=trimesh.util.concatenate([branches,crown]);wood.vertices[:,1]*=-1;wood.invert()
        low=-mesh_heights(wood,swept)
        valid=np.isfinite(low)&np.isfinite(grade_floor)
        if valid.any():
            clearance=float(np.min(low[valid]-grade_floor[valid]))
            if clearance<2.85:
                rejected[k]='low branch would overhang a mapped approach'; continue
    key=f"{stem['node'][:7]}_CentralSurveyTree{k:02}"
    for role,mesh in [('bark',branches),('foliage',crown)]:
        scene.add_geometry(mesh.copy().apply_translation(-origin),node_name=key+'_'+role)
    crown_ledger.append({**t,'model_key':key,'matched_older_cells':n,'older_raw_cells':len(xy0),'primary_cells':len(xy),
                         'before_mae_m':e0,'after_mae_m':e1,'crown_plan_m2':float(cover.area),
                         'old_top_navd88_m':float(old_mesh.bounds[1,1]),'new_top_navd88_m':float(crown.bounds[1,1]),
                         'current_walk_min_clearance_m':clearance,'heldout_xy':xy0[common].tolist(),'heldout_z':z0[common].tolist()})
    print(k,len(xy),n,round(e0,3),round(e1,3),clearance,flush=True)
print('rejected',rejected,flush=True)
if not crown_ledger:raise ValueError('No central candidates passed independent crown samples')
asset=here/'central-fitted-trees.glb';scene.export(asset)
(here/'fitted-central.json').write_text(json.dumps({'trees':crown_ledger,'rejected':rejected,'mesh_sha256':checksum(asset),
       'source_place_sha256':checksum(place),'stock':stock['stock_signatures'],'origin':origin.tolist()},indent=2,allow_nan=False))
