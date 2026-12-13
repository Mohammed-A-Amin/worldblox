"""Recover the photographed south stair and ramp at Zellerbach Hall."""
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'ground-photo-campus-v21-verified'
HOST = 'r04_c03_w24025430_0_0_0_building'
PREFIX = 'r04_c03_zellerbach_south_access_'
SCALE = .28
PHOTO = HERE.parents[1] / 'accessibility-photos/83bd181c03df2bbc90.jpg'
ORIGIN = np.array([783.0683062573597, 57.,405.1282866519269])
A = np.array([-7.33,-2.81])
AXIS = np.array([6.5,2.55])/np.hypot(6.5,2.55)
SIDE = np.array([AXIS[1],-AXIS[0]])
CONCRETE = (171,167,152,255)
METAL = (109,110,106,255)


def profile():
    source=json.loads((HERE.parent/'51/review.json').read_bytes())['extent_m']
    a,u,v=(np.asarray(source[k]) for k in (
        'start_east_south','axis_south_to_north_east_south','outward_east_south'))
    face=np.array([u,v])
    center=a+A@face
    along,left=np.array([AXIS,SIDE])@face
    m=np.eye(4)
    m[:3,0]=[along[0],0,along[1]]
    m[:3,2]=[left[0],0,left[1]]
    m[:3,3]=np.array([center[0],0,center[1]])-ORIGIN
    return m


def cast(t,l):
    return 79.82 + np.clip(t-.82,0,5.16)*.073 - .009*(l+.72)


def plaza_level(t,l):
    return 80.173+np.clip(t-3.05,0,3.35)*.008 - .002*l


def solid(t0,t1,l0,l1,fn,color=CONCRETE):
    coords=np.array([[t0,l0],[t1,l0],[t1,l1],[t0,l1]])
    top=np.c_[coords[:,0],fn(*coords.T),coords[:,1]]
    bottom=top.copy()
    bottom[:,1]=79.27
    face=[[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],
          [1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]]
    mesh=trimesh.Trimesh(np.r_[top,bottom],faces=face,process=False)
    mesh.fix_normals()
    mesh.visual.vertex_colors=np.tile(color,(len(mesh.vertices),1))
    return mesh


def rod(a,b,r):
    m=trimesh.creation.cylinder(radius=r,segment=[a,b],sections=8)
    m.visual.vertex_colors=np.tile(METAL,(len(m.vertices),1))
    return m


def build():
    ramps=[solid(t0,t1,-1.82,.10,cast) for t0,t1 in zip([-.20,.82,5.98],[.82,5.98,7.15])]
    rails=[]
    landing=[solid(6.16,6.94,.10,2.56,plaza_level)]
    curb=[solid(.90,2.45,-2.18,-1.88,lambda t,l:80.34+0*t),
          solid(2.45,7.15,-2.18,-1.82,lambda t,l:80.34+0*t)]
    for l,start,end in ((-1.75,.85,6.92),(.14,1.29,4.33)):
        positions=np.linspace(start,end,6)
        surface=cast(positions,l) if l<0 else np.minimum(80.18,79.82+.215*np.maximum(0,positions-1.31))
        heights=surface+.86
        for t,y,top in zip(positions,surface,heights):
            rails.append(rod([t,y-.045,l],[t,top,l],.023))
        for i in range(len(positions)-1):
            rails.append(rod([positions[i],heights[i],l],[positions[i+1],heights[i+1],l],.031))
    return trimesh.util.concatenate([*ramps,*landing,*curb]),trimesh.util.concatenate(rails)


def local(mesh,blob,inv):
    vertices=(geometry_columns(mesh,blob)[0]+mesh['center'])*SCALE
    return trimesh.transform_points(vertices.reshape(-1,3),inv).reshape(-1,3,3)


def packed(mesh,label,walk,transform,arrays,meta):
    name=PREFIX+label
    _,_,folder,images,stage=preview_document(name,SCALE)
    pack_node(transform,mesh,{'vertex_colors':mesh.visual.vertex_colors},np.zeros(3),SCALE,folder,images,stage,name,None)
    row,=stage['meshes']
    data=_native_blob(children_by_name(folder)[row['key']])
    row={**row,'key':name+'_1','walkable':walk}
    if row['key'] in arrays:
        raise ValueError('South Zellerbach access patch already present')
    _verify_mesh(row,data,meta)
    return row,data


def heights(mesh,points):
    t,l=np.asarray(points).T
    eyes=np.c_[t,np.full(len(t),82.),l]
    hit,ids,_=mesh.ray.intersects_location(eyes,np.tile([0,-1,0],(len(t),1)),multiple_hits=False)
    out=np.full(len(t),np.nan)
    out[ids]=hit[:,1]
    return out


def context(meta,arrays,inv):
    hits=[]
    for row in meta['meshes']:
        node=row['node']
        if not row.get('walkable') or not node.startswith(('r04_c03_','r05_c03_','r04_c04_','r05_c04_')):
            continue
        if not (node.endswith('_ground') or any(k in node for k in ('pavers','concrete','asphalt','entry_landing'))):
            continue
        pts=local(row,_native_blob(arrays[row['key']]),inv)
        keep=(pts.min(axis=1)<[8.1,81.6,3.5]).all(axis=1)
        keep&=(pts.max(axis=1)>[-1.0,77.,-2.9]).all(axis=1)
        if keep.any():
            hits.append(pts[keep])
    return from_triangles(np.concatenate(hits))


def survey(ground,detail):
    readings=[]
    for name in ('primary','older'):
        values=np.load(HERE/(name+'.npy'))
        uv=values[:,[0,2]]-A
        t,l,y=uv@AXIS,uv@SIDE,values[:,1]
        controls=(t>=-3)&(t<0)&(abs(l)<3)&(y>79.5)&(y<80.35)
        if np.count_nonzero(controls)<20:
            raise ValueError('Too few fixed flat apron datum samples')
        readings.append((name,t,l,y,float(np.median(y[controls])),int(np.count_nonzero(controls))))
    results=[]
    for name,t,l,y,datum,count in readings:
        offset=readings[0][4]-datum
        expected=cast(t,l)
        keep=(t>.1)&(t<7.0)&(l>-1.53)&(l<-.26)&(abs(y+offset-expected)<.23)
        z=np.c_[t[keep],l[keep]]
        before=heights(ground,z)
        after=np.maximum(before,heights(detail,z))
        raw=np.c_[abs(y[keep]-before),abs(y[keep]-after)]
        observed=y[keep]+offset
        delta=np.c_[abs(observed-before),abs(observed-after)]
        if len(z)<25 or not np.isfinite(delta).all() or not delta[:,1].mean()<delta[:,0].mean()-.02:
            raise ValueError(f'No support for Zellerbach {name} correction: {len(z)}, {delta.mean(axis=0)}')
        results.append({'dataset':name,'samples':len(z),'raw_before_mae_m':float(raw[:,0].mean()),
                        'raw_after_mae_m':float(raw[:,1].mean()),'datum_offset_from_unmodified_flat_apron_m':offset,
                        'flat_control_samples':count,'before_mae_m':float(delta[:,0].mean()),
                        'after_mae_m':float(delta[:,1].mean())})
    return results


def validate_ramp(ground,detail):
    all_steps=[]
    for offset in (-1.44,-1.10,-.75,-.40):
        ts=np.arange(-.55,6.44,.075)
        ls=np.arange(offset+.065,2.80,.065)
        points=np.vstack([np.c_[ts,np.full(len(ts),offset)],
                          np.c_[np.full(len(ls),ts[-1]),ls]])
        prev=heights(ground,points)
        new=heights(detail,points)
        actual=np.where(np.isfinite(new),np.fmax(prev,new),prev)
        all_steps.append(abs(np.diff(actual)))
    max_step=float(max(row.max() for row in all_steps))
    if not max_step<.19:
        raise ValueError(f'Zellerbach ramp does not connect native approaches: {max_step:.3f}m')
    return {'cross_section_lanes':4,'traversal_rays':sum(len(row)+1 for row in all_steps),'max_native_adjacent_step_m':max_step}


def replay(place):
    if checksum(PHOTO)!='76fc8a37cfb9bb50a21648e08bbc34a56934feb0394f239b9e178084c7c57fbb':
        raise ValueError('Zellerbach south access reference changed')
    tf=profile()
    inverse=np.linalg.inv(tf)
    tree=ET.parse(place)
    root=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(root)['WorldbloxPreview'])
    entry=_value(payload['manifest'])
    meta=json.loads(entry.text)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    if json.loads(prior)!={'place':place.name,**meta} or meta['metersPerStud']!=SCALE:
        raise ValueError('Unexpected packed campus scale or conversion manifest')
    arrays=children_by_name(payload['Geometry'])
    surfaces,rails=build()
    parts=[packed(m,k,w,tf,arrays,meta) for m,k,w in ((surfaces,'concrete',True),(rails,'railings',False))]
    walk=from_triangles(local(*parts[0],inverse))
    old=context(meta,arrays,inverse)
    scans=survey(old,walk)
    paths=validate_ramp(old,walk)
    for row,data in parts:
        put_bytes(payload['Geometry'],row['key'],data)
        meta['meshes'].append(row)
        meta['triangles']+=row['faces']
    entry.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior)
    return {'nodes':[r['node'] for r,_ in parts],'place_sha256':digest,
            'added_triangles':sum(r['faces'] for r,_ in parts),'survey':scans,'ramp':paths,
            'observed_adjacent_stair_rises':3,'span_m':7.35,'built_ramp_walk_width_m':1.62,
            'sources':['https://odac.berkeley.edu/wayfinding/campus-buildings/zellerbach-hall',
                       'https://www.openstreetmap.org/way/1367997073','https://www.openstreetmap.org/way/1367997074'],
            'limitations':'South exposed ramp and its paved side turn only. Adjacent stairs, the covered box-office access, and door thresholds require separate changes to native paving or walls. Rail member sizes are estimates. Rail placement is fit to the survey bands and photographer view.'}


if __name__=='__main__':
    src=once(BASE)
    folder=HERE/'native-preview'
    folder.mkdir(exist_ok=True)
    dst=folder/src.name
    shutil.copy2(src,dst)
    shutil.copy2(src.with_name('conversion.json'),dst.with_name('conversion.json'))
    proof=replay(dst)
    spec={'baseline':str(src),'patch':str(dst),'patch_sha256':proof['place_sha256'],
          'key':'zellerbach-south-exterior-access',
          'nodes':'^(?:'+'|'.join(map(re.escape,proof['nodes']))+')$'}
    (folder/'merge-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    (folder/'receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))
