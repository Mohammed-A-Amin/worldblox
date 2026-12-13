"""Replay the two survey-resolved stair flights and plaza surfaces on Dwinelle's east side."""
import base64
from collections import defaultdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from trimesh.visual.texture import TextureVisuals

from audit_native_walls import streamed_values
from benchmark_native import children_by_name, geometry_columns, load_place, once, read
from merge_checked_native import field, folder_body, open_mapping, serialized, write_with_edits
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.studio_preview import pack_node, preview_document

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'ground-photo-campus-v20-verified'
DEST=HERE/'Berkeley - Dwinelle East Plaza.rbxlx'
TILE='r03_c04'
PREFIX=TILE+'_dwinelle_east_plaza_'
LOWER_EDGES=np.array([17.98,18.39,18.83,19.25])
UPPER_EDGES=np.array([4.22,4.62,5.02,5.44,5.83,6.02])
REFERENCE=[
    'https://odac.berkeley.edu/wayfinding/campus-buildings/dwinelle-hall',
    'https://tdps.berkeley.edu/node/165',
    'https://www.openstreetmap.org/way/1318022263',
    'https://www.openstreetmap.org/way/1318022265',
    'https://www.fisheries.noaa.gov/inport/item/71712',
    'https://www.fisheries.noaa.gov/inport/item/58957',
]


def trimmed_floor(points, s, d, y_low, y_high):
    keep=(points[:,0]>s[0])&(points[:,0]<s[1])&(points[:,1]>d[0])&(points[:,1]<d[1])
    keep&=(points[:,2]>y_low)&(points[:,2]<y_high)
    group=points[keep]
    if len(group)<12:
        raise ValueError(f'Insufficient survey stations around treads at {d}')
    return group


def fit_slope(points,z_range,y_range):
    q = trimmed_floor(points,(14,28),z_range,*y_range)
    matrix=np.c_[q[:,:2],np.ones(len(q))]
    fit=np.linalg.lstsq(matrix,q[:,2],rcond=None)[0]
    accept=abs(matrix@fit-q[:,2])<.035
    return np.linalg.lstsq(matrix[accept],q[accept,2],rcond=None)[0]


def flat(points,a,b,seed):
    margin=min(.066,(b-a)*.22)
    q=trimmed_floor(points,(15,27),(a+margin,b-margin),seed-.09,seed+.09)
    return np.array([0,0,np.median(q[:,2])])


def fit_sections(points):
    # The riser transitions are apparent as changes in the depth-sorted returns.
    # The perpendicular front edge is also visible across the official ground photo.
    sections=[]
    sections.append(('upper_landing',1.82,UPPER_EDGES[0],flat(points,3.01,3.83,85.10)))
    for i,(a,b,h) in enumerate(zip(UPPER_EDGES,UPPER_EDGES[1:],[84.96,84.83,84.70,84.56,84.43])):
        sections.append((f'upper_tread_{i+1:02}',a,b,flat(points,a,b,h)))
    middle_plane=fit_slope(points,(6.30,17.86),(84.19,84.47))
    sections.append(('middle_terrace',UPPER_EDGES[-1],LOWER_EDGES[0],middle_plane))
    for i,(a,b,h) in enumerate(zip(LOWER_EDGES,LOWER_EDGES[1:],[84.12,83.98,83.86])):
        sections.append((f'lower_tread_{i+1:02}',a,b,flat(points,a,b,h)))
    sections.append(('lower_apron',LOWER_EDGES[-1],20.85,fit_slope(points,(19.33,21.15),(83.62,83.90))))
    return sections


def solid(start, end, plane, frame):
    a,b,c=plane
    # Restrict to the common, unobstructed band shared by both surveys and the historic photo.
    s0,s1=12.78,29.94
    uv=np.array([[s0,start],[s1,start],[s1,end],[s0,end]])
    east_south=uv@frame[1:]+frame[0]
    high=uv@np.array([a,b])+c
    top=np.c_[east_south[:,0],high,east_south[:,1]]
    bottom=top.copy()
    bottom[:,1]=82.00
    faces=np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],
                    [4,5,1],[4,1,0],[5,6,2],[5,2,1],
                    [6,7,3],[6,3,2],[7,4,0],[7,0,3]])
    mesh=trimesh.Trimesh(np.vstack([top,bottom]),faces,process=False)
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError('Rebuilt outside stair tread is not a closed volume')
    mesh.visual=TextureVisuals(uv=mesh.vertices[:,[0,2]]*.70,material=trimesh.visual.material.PBRMaterial())
    return mesh


def local_native(geometry, blobs, origin, scale, frame, walkable_only=True):
    parts=[]
    context=[]
    donor_maps=None
    for r in geometry:
        if r['node'].removeprefix('Collision-')[:7]!=TILE:
            continue
        if walkable_only and not r.get('walkable'):
            continue
        pts=geometry_columns(r,blobs[r['key']])[0].astype(float)
        xyz=(pts+r['center'])*scale+origin
        uv=(xyz[:,:,[0,2]]-frame[0])@frame[1:].T
        inside=((uv.max(axis=1)>[12.6,1.5])&(uv.min(axis=1)<[30.2,25.5])).all(axis=1)
        if not inside.any():
            continue
        chunk=xyz[inside].reshape(-1,3)
        mesh=trimesh.Trimesh(chunk,np.arange(len(chunk)).reshape(-1,3),process=False)
        context.append(mesh)
        name=r['node'].removeprefix('Collision-')
        if name.startswith(TILE+'_concrete_') and r['maps']:
            donor_maps=r['maps']
        if name.endswith('_ground') or name.startswith((TILE+'_concrete_',TILE+'_asphalt_',TILE+'_pavers_',PREFIX)):
            parts.append(mesh)
    if not parts or not donor_maps:
        raise ValueError('Cannot find a packed Dwinelle concrete and terrain donor')
    return trimesh.util.concatenate(parts),trimesh.util.concatenate(context),donor_maps


def datum(probes, sections, ground, f):
    s,d,y=probes[:,:3].T
    valid=(s>13.1)&(s<29.56)&(d>1.9)&(d<20.72)&(y>83.48)&(y<85.76)
    values=probes[valid]
    xy=values[:,:2]@f[1:]+f[0]
    expected=np.full(len(values),np.nan)
    for _,a,b,plane in sections:
        take=(values[:,1]>=a)&(values[:,1]<b)
        expected[take]=np.c_[values[take,:2],np.ones(take.sum())]@plane
    # Older returns include handrails and walls. Exclude heights above modeled
    # pedestrian elevation by more than a whole riser, and report masked counts.
    keep=values[:,2]-expected<.21
    keep &= np.isfinite(expected)
    return values[keep],xy[keep],len(values)-int(keep.sum())


def height_grade(dataset, xy, old, new):
    before=mesh_heights(old,xy)
    after=mesh_heights(new,xy)
    if not np.isfinite([before,after]).all():
        raise ValueError('Dwinelle site samples do not hit native floor')
    return {'returns':len(dataset),'before_mae_m':float(np.mean(abs(before-dataset[:,2]))),
            'after_mae_m':float(np.mean(abs(after-dataset[:,2])))}


def verification(frame, parts, context, origin, sections):
    s=np.linspace(13.1,29.6,17)
    d=np.arange(1.90,21.60,.042)
    xy=np.asarray([(a,b) for a in s for b in d])@frame[1:]+frame[0]
    level=mesh_heights(parts,xy)
    if not np.isfinite(level).all():
        raise ValueError('A sampled walking lane drops through the new floor')
    rises=np.abs(np.diff(level.reshape(len(s),-1),axis=1))
    above=np.c_[xy[:,0],level+.025,xy[:,1]]
    hit,ids,_=context.ray.intersects_location(above,np.tile([0,1,0],(len(above),1)),multiple_hits=False)
    collision=int(np.count_nonzero(hit[:,1]-above[ids,1]<2.10))
    if collision or rises.max()>.205:
        raise ValueError(f'Native plaza approach is blocked or has a high riser: {collision}, {rises.max()}')
    return {'samples':len(xy),'lanes':len(s),'max_adjacent_change_m':float(rises.max()),
            'overhead_hits_under_2_125m':collision}


def run():
    source=once(BASE)
    geo=read(BASE/'Rebuilt/geometry/manifest.json')
    origin=np.asarray(geo['assembled_origin_east_up_south_m'])
    loc=read(HERE.parent/'dwinelle-east/frame.json')
    frame=np.array([loc[k] for k in ('start','along','outward')])
    primary=np.load(HERE/'new.npy')
    older=np.load(HERE/'old.npy')
    # Spatial split within the newer survey. All older returns are read only after fitting.
    spatial=(np.floor(primary[:,0]*1.7).astype(int)%3!=0)
    sections=fit_sections(primary[spatial])
    manifest,_,blobs,_,_=load_place(source)
    scale=manifest['metersPerStud']
    existing,context,maps=local_native(manifest['meshes'],blobs,origin,scale,frame)
    _,_,arrays,images,packed=preview_document('Surveyed Dwinelle exterior terraces',scale)
    for name,start,end,plane in sections:
        shape=solid(start,end,plane,frame)
        previous=len(packed['meshes'])
        pack_node(np.eye(4),shape,{},-origin,scale,arrays,images,packed,PREFIX+name,None)
        for row in packed['meshes'][previous:]:
            key=f'dwinelle-slab-{name}-{row["chunk"]}'
            children_by_name(arrays)[row['key']].find('Properties/string[@name="Name"]').text=key
            row.update(key=key,maps=maps,walkable=True)
    with open_mapping(source) as stream:
        lo,hi,whole=field(stream,'manifest')
        whole['meshes'].extend(packed['meshes'])
        whole['triangles']=sum(r['faces'] for r in whole['meshes'])
        a=folder_body(stream,'Geometry')
        binary=b''.join(ET.tostring(x,encoding='utf-8') for x in arrays)
        write_with_edits(stream,DEST,[(a,a,binary),(lo,hi,serialized(whole))])
    _,text=next(streamed_values(DEST,{'manifest'}))
    p=json.loads(text)
    selected={r['key']:r for r in p['meshes'] if r['node'].startswith(PREFIX)}
    raw=defaultdict(dict)
    for (_,key,chunk),payload in streamed_values(DEST,{'Geometry'},keys=selected):
        raw[key][chunk]=payload
    native=[]
    for key,row in selected.items():
        blob=base64.b64decode(''.join(value for _,value in sorted(raw[key].items())),validate=True)
        values=(geometry_columns(row,blob)[0].astype(float)+row['center'])*scale+origin
        v=values.reshape(-1,3)
        native.append(trimesh.Trimesh(v,np.arange(len(v)).reshape(-1,3),process=False))
    assert len(native)>=len(sections)
    deliver=trimesh.util.concatenate([existing,*native])
    checks={}
    for name,group in [('heldout_2021',primary[~spatial]),('independent_2018',older)]:
        observed,xy,discarded=datum(group,sections,existing,frame)
        stats=height_grade(observed,xy,existing,deliver)
        if stats['after_mae_m']>.15 or stats['after_mae_m']>.32*stats['before_mae_m']:
            raise ValueError(f'Survey validation failed for {name}: {stats}')
        checks[name]={**stats,'excluded_above_photographed_walk_level':discarded}
    extra=verification(frame,deliver,context,origin,sections)
    print(checks,extra,flush=True)
    proof={'status':'native_mesh_verified','sources':REFERENCE,'survey_grades':checks,'packed_walk_probes':extra,
           'areas':{'width_m':17.16,'depth_m':19.03,'modeled_stair_rises':9},
           'scope_limits':'Door threshold and north wheelchair ramp excluded. Stair runs use break stations estimated from the source returns and the documented arrangement.',
           'merge_spec':{'key':'dwinelle-east-surveyed-plaza','baseline':str(source),'patch':str(DEST),
                         'patch_sha256':checksum(DEST),'nodes':r'^r03_c04_dwinelle_east_plaza_'}}
    write_json(HERE/'receipt.json',proof)


if __name__=='__main__':
    run()
