"""Replay survey-screened terrain beds and verify unloaded native mesh heights."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import geometry_columns, load_place, once, read
from merge_checked_native import field, open_mapping, packed_group, serialized, write_with_edits
from screen import HERE, BASE
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

DTYPES = ('<f4','<f4','<f4','u1')
DEST = HERE/'Berkeley - Surveyed Stair Terrain.rbxlx'


@dataclass(frozen=True)
class Frame:
    case: dict

    @property
    def length(self):
        return self.case['length_m']

    @property
    def width(self):
        return self.case['width_m']

    def xy(self, local):
        return local @ np.asarray(self.case['axes']) + self.case['start']

    def local(self, xy):
        return (xy-self.case['start']) @ np.asarray(self.case['axes']).T

    def layout(self):
        length,width=self.length,self.width
        z=width*np.array([-.50,-.39,0,.39,.50])
        x=np.unique(np.r_[0,.12,self.case['tread_stations_m'],length-.12,length])
        outline=shapely.box(0,-width*.5,length,width*.5)
        cells=shapely.STRtree([shapely.box(a,c,b,d) for a,b in zip(x,x[1:]) for c,d in zip(z,z[1:])])
        return outline,cells

    def lower(self, station, side, height):
        course=self.case
        target=np.interp(station,course['tread_stations_m'],course['tread_heights_m'])-.145
        feather=np.minimum.reduce((station/.12,(self.length-station)/.12,
                                  (self.width*.5-abs(side))/(self.width*.11)))
        return height - np.clip(height-target,0,.85)*np.clip(feather,0,1)


def split_face(flat, outline, grid):
    polygon=shapely.Polygon(flat)
    chosen=grid.query(polygon,predicate='intersects')
    if not len(chosen):
        return None
    pieces=[polygon.intersection(grid.geometries[i]) for i in chosen]
    if sum(part.area for part in pieces) < 1e-9:
        return None
    pieces.extend(shapely.get_parts(polygon.difference(outline)))
    pieces=[piece for part in pieces for piece in shapely.get_parts(part)
            if piece.geom_type=='Polygon' and piece.area>1e-10]
    triangles=shapely.orient_polygons(shapely.get_parts(shapely.constrained_delaunay_triangles(pieces)),
                                     exterior_cw=True)
    return np.array([np.asarray(t.exterior.coords)[:3] for t in triangles])


def sculpt(columns, frame):
    positions=columns[0]
    uvw=frame.local(positions[:,:,[0,2]])
    outline,grid=frame.layout()
    minimum,maximum=np.asarray(outline.bounds).reshape(2,2)
    in_bounds=(uvw.max(axis=1)>=minimum).all(axis=1) & (uvw.min(axis=1)<=maximum).all(axis=1)
    up=np.cross(positions[:,1]-positions[:,0],positions[:,2]-positions[:,0])[:,1]>1e-8
    rebuilt,removed=[],[]
    for i in np.flatnonzero(in_bounds&up):
        source=uvw[i]
        target=split_face(source,outline,grid)
        if target is None:
            continue
        bary=(target-source[0]) @ np.linalg.inv(source[1:]-source[0])
        weights=np.concatenate([1-bary.sum(axis=-1,keepdims=True),bary],axis=-1)
        out=[weights@col[i] for col in columns]
        old=out[0][:,:,1]
        replacement=frame.lower(*target.transpose(2,0,1),old)
        if np.max(old-replacement) < 1e-5:
            continue
        old[:]=replacement
        normal=np.cross(out[0][:,1]-out[0][:,0],out[0][:,2]-out[0][:,0])
        sizes=np.linalg.norm(normal,axis=1)
        keep=sizes>1e-10
        out[1]=np.repeat((normal/np.maximum(sizes[:,None],1e-10))[:,None],3,axis=1)
        rebuilt.append([c[keep] for c in out])
        removed.append(i)
    if not removed:
        return None
    keep=np.ones(len(positions),dtype=bool)
    keep[removed]=False
    return [np.concatenate([c[keep],*[v[j] for v in rebuilt]]) for j,c in enumerate(columns)]


def ground_body(rows, origin, scale, blobs, changed):
    parts=[]
    for r in rows:
        if r['key'] in changed:
            xyz=changed[r['key']][0]
        else:
            xyz=(geometry_columns(r,blobs[r['key']])[0].astype(float)+r['center'])*scale+origin
        parts.append(xyz)
    xyz=np.concatenate(parts).reshape(-1,3)
    return trimesh.Trimesh(xyz,np.arange(len(xyz)).reshape(-1,3),process=False)


def grades(frame, cloud, terrain, paving):
    # Dense lanes demonstrate exposed steps. Separate native projections of the
    # independent survey returns evaluate measured geometry fidelity.
    lanes=frame.xy(np.array([(s,w*frame.width) for s in np.linspace(.14,frame.length-.14,101)
                           for w in (-.31,0,.31)]))
    xy=np.vstack([lanes,cloud[:,1:3]])
    raw=mesh_heights(terrain,xy)
    deck=mesh_heights(paving,xy)
    if not np.isfinite(raw).all() or not np.isfinite(deck).all():
        return None
    buried=int(np.count_nonzero(raw[:len(lanes)]-deck[:len(lanes)]>.02))
    error=abs(np.fmax(raw[len(lanes):],deck[len(lanes):])-cloud[:,3])
    return {'buried':buried,'lane_probes':len(lanes),'flights':[
        {'count':int(np.sum(cloud[:,0]==k)),'mae_m':float(np.mean(error[cloud[:,0]==k]))} for k in (0,1)
    ]}


def passes(before,after):
    return (before and after and after['buried'] <= before['buried']*.65 and all(
        b['mae_m']-a['mae_m'] >= .007 and a['mae_m'] < b['mae_m']*.94
        for b,a in zip(before['flights'],after['flights'],strict=True)))


def outside_controls(frame):
    offsets=np.linspace(-.32,frame.length+.32,45)
    sides=frame.width*np.array([-.77,-.52,.52,.77])
    ring=[(x,y) for x in offsets for y in sides]
    ring.extend((x,y) for x in (-.07,frame.length+.07)
                for y in np.linspace(-frame.width*.49,frame.width*.49,41))
    return frame.xy(np.asarray(ring))


def write_candidate(source, updates, origin, scale):
    with open_mapping(source) as src:
        lo,hi,payload=field(src,'manifest')
        rows={r['key']:r for r in payload['meshes']}
        edits=[]
        for key,cols in updates.items():
            row=rows[key]
            coords=(cols[0]-origin)/scale-row['center']
            packed,counts=pack_corners(list(zip([coords,*cols[1:]],DTYPES)))
            if max(counts)>=65536 or len(coords)>20000:
                raise ValueError(f'Deltas exceeded an existing packed native part budget {key}')
            row.update(counts=counts,faces=len(coords))
            holder=ET.Element('data')
            put_bytes(holder,key,packed)
            start,end=packed_group(src,'Geometry',key)
            edits.append((start,end,ET.tostring(holder[0],encoding='utf-8')))
        payload['triangles']=sum(row['faces'] for row in rows.values())
        edits.append((lo,hi,serialized(payload)))
        write_with_edits(src,DEST,edits)


def run():
    cases=read(HERE/'screen.json')
    observations=np.load(HERE/'survey-probes.npz')
    manifest=read(BASE/'Rebuilt/geometry/manifest.json')
    origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
    tiles=list(Grid(manifest['bounds_wsen']).tiles())
    lookup={tile.key:i for i,tile in enumerate(tiles)}
    index=shapely.STRtree([tile.polygon for tile in tiles])
    source=once(BASE)
    payload,_,blobs,_,_=load_place(source)
    scale=payload['metersPerStud']
    catalog=furniture_free_geometry(payload,blobs,origin,index)
    updates={}
    grouped=defaultdict(list)
    for case in cases['cases']:
        grouped[case['tile']].append(case)
    accepted,rejected=[],[]
    for tile, these in grouped.items():
        layer=catalog[lookup[tile]]
        rows=layer['ground']
        owned=[r for r in rows if r['node']==tile+'_ground']
        paving=tile_surfaces(layer['route'],blobs,origin,scale)
        for case in these:
            frame=Frame(case)
            cloud=observations[case['way']]
            old=ground_body(rows,origin,scale,blobs,updates)
            before=grades(frame,cloud,old,paving)
            change={}
            for r in owned:
                key=r['key']
                if key in updates:
                    given=updates[key]
                else:
                    given=geometry_columns(r,blobs[key])
                    given[0]=(given[0].astype(float)+r['center'])*scale+origin
                result=sculpt(given,frame)
                if result is not None:
                    change[key]=result
            after_mesh=ground_body(rows,origin,scale,blobs,{**updates,**change})
            after=grades(frame,cloud,after_mesh,paving)
            test=outside_controls(frame)
            res=abs(mesh_heights(old,test)-mesh_heights(after_mesh,test))
            deviation=float(max(res))
            if change and passes(before,after) and np.isfinite(res).all() and deviation<=.00002:
                updates.update(change)
                accepted.append({'way':case['way'],'tile':tile,'before':before,'after':after,
                                 'changed_packed_chunks':sorted(change),'outside_probes':len(test),
                                 'outside_max_displacement_m':deviation})
            else:
                rejected.append({'way':case['way'],'tile':tile,'before':before,'after':after,
                                 'outside_max_displacement_m': deviation if np.isfinite(deviation) else None})
    if not updates:
        raise ValueError(f'No accepted stair corrections: {rejected}')
    write_candidate(source,updates,origin,scale)
    packed,_,native,_,_=load_place(DEST)
    derived=furniture_free_geometry(packed,native,origin,index)
    audited=[]
    for proof in accepted:
        tile,way=proof['tile'],proof['way']
        frame=Frame(next(c for c in grouped[tile] if c['way']==way))
        cloud=observations[way]
        layer=derived[lookup[tile]]
        earth=tile_surfaces(layer['ground'],native,origin,scale)
        paved=tile_surfaces(layer['route'],native,origin,scale)
        now=grades(frame,cloud,earth,paved)
        original=ground_body(catalog[lookup[tile]]['ground'],origin,scale,blobs,{})
        test=outside_controls(frame)
        gap=abs(mesh_heights(original,test)-mesh_heights(earth,test))
        if not passes(proof['before'],now) or not np.isfinite(gap).all() or max(gap)>.00002:
            raise ValueError(f'Baked terrain fails independent grade or off-flight support check: {proof}, {now}')
        audited.append({**proof,'after':now,'outside_max_displacement_m':float(max(gap))})
    nodes=sorted({r['node'] for r in payload['meshes'] if r['key'] in updates})
    spec={'key':'survey-supported-campus-stair-bed-replay','baseline':str(source),'patch':str(DEST),
          'patch_sha256':checksum(DEST),'nodes':'^(?:'+'|'.join(map(re.escape,nodes))+')$'}
    write_json(HERE/'receipt.json',{'status':'verified','eligible_routes':cases['eligible_routes'],
                                   'accepted':audited,'rejected':rejected,'merge_spec':spec})
    print('Accepted',len(audited),'ground patches across',len(nodes),'tiles and',len(updates),'native buffers',flush=True)


if __name__=='__main__':
    run()
