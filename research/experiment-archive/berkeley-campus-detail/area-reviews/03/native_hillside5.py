"""Replay the measured Hillside 5 roof, connected wall band, and closed proxy."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

FEATURE='w35894521'
HOST='r00_c07_w35894521_0_0_0_building'
ANCHOR=139.2
ROOF=HOST+'-roof-finish'
WALL=HOST+'-wall-finish'
PROXY='Collision-'+HOST
ARCHIVE='0afd7c3d6239f7a3f66c33350ca2b02363ee8bcf11c44e71be42ee19c8a4b820'


def _mesh(points):
    points=points.reshape(-1,3)
    return trimesh.Trimesh(points,np.arange(len(points)).reshape(-1,3),process=False)


def _clip(poly, boundary):
    if len(poly)<3:
        return np.empty((0,poly.shape[1]))
    signed=poly[:,:3]@boundary[:3]+boundary[3]
    keep=signed>=-1e-10
    new=[]
    for index in range(len(poly)):
        before=index-1
        if keep[index]!=keep[before]:
            a,b=poly[before],poly[index]
            fraction=signed[before]/(signed[before]-signed[index])
            new.append(a+(b-a)*np.clip(fraction,0,1))
        if keep[index]: new.append(poly[index])
    return np.asarray(new).reshape(-1,poly.shape[1])


def _fan(poly):
    result=[]
    for i in range(1,len(poly)-1):
        tri=poly[[0,i,i+1]]
        if np.linalg.norm(np.cross(tri[1,:3]-tri[0,:3],tri[2,:3]-tri[0,:3]))>1e-8:
            result.append(tri)
    return result


def _bend(columns, planes, old_top):
    """Split onto roof planes before warping every upper-shell corner and its normal."""
    points=columns[0]
    if points[:,:,1].max()<=ANCHOR:
        return columns
    lower=np.array([0.,-1.,0.,ANCHOR])
    source=np.concatenate(columns,axis=2)
    output=[]
    for face in source:
        if face[:,1].max()<=ANCHOR:
            output.append(face)
            continue
        output.extend(_fan(_clip(face,lower)))
        top=_clip(face,-lower)
        for index,plane in enumerate(planes):
            contiguous=top
            for neighbor in range(len(planes)):
                if index==neighbor: continue
                contiguous=_clip(contiguous,planes[neighbor]-plane)
            if len(contiguous)<3: continue
            sy=(contiguous[:,:3]@plane[:3]+plane[3]-ANCHOR)/(old_top-ANCHOR)
            relative=(contiguous[:,1]-ANCHOR)/(old_top-ANCHOR)
            contiguous[:,1]=ANCHOR+(contiguous[:,1]-ANCHOR)*sy
            normals=contiguous[:,3:6]
            normals[:,1]/=sy
            normals[:,0]-=relative*plane[0]*normals[:,1]
            normals[:,2]-=relative*plane[2]*normals[:,1]
            normals/=np.linalg.norm(normals,axis=1,keepdims=True)
            output.extend(_fan(contiguous))
    sizes=np.cumsum([col.shape[-1] for col in columns])[:-1]
    return np.split(np.asarray(output),sizes,axis=2)


def _planes(control):
    fit=control['fit']; center=np.asarray(fit['center_east_south_m']); axis=np.asarray(fit['axis_east_south'])
    cross=np.array([-axis[1],axis[0]])
    peak,ridge,slope,tilt,start,end,hip=fit['peak_ridge_offset_cross_slope_along_tilt_hip_start_hip_end_hip_slope']
    coefficients=np.asarray([[tilt,-slope,peak+slope*ridge],[tilt,slope,peak-slope*ridge],
        [tilt+hip,0,peak-hip*start],[tilt-hip,0,peak+hip*end]])
    gradients=coefficients[:,:2]@np.stack((axis,cross))
    return np.c_[gradients[:,0],np.zeros(4),gradients[:,1],coefficients[:,2]-gradients@center]


def _stored(info, columns, origin, scale, *, fixed_center=None):
    values=list(columns)
    points=(values[0]-origin)/scale
    center=points.reshape(-1,3).mean(axis=0) if fixed_center is None else np.asarray(fixed_center)
    values[0]=points-center
    if len(values)==4: values[-1]=np.rint(values[-1])
    blob,counts=pack_corners(list(zip(values,('<f4','<f4','<f4','u1')[:len(values)],strict=True)))
    return {**info,'center':center.tolist(),'counts':counts,'faces':len(points)},blob


def _source_nodes(meta):
    return {row['node']:row for row in meta['meshes'] if row['node'] in {HOST,ROOF,WALL,PROXY}}


def _footprint(triangles):
    polygons=shapely.polygons(triangles[:,:,[0,2]])
    return shapely.union_all(polygons[shapely.area(polygons)>1e-10])


def apply_hillside5(place, manifest, evidence, reference):
    """Apply one building's accepted geometry and keep its fitted volume closed."""
    place=Path(place); evidence=Path(evidence); reference=Path(reference)
    table=read(evidence/'hillside5-roof-grade.json')
    archive=evidence/'hillside5-roof-candidate.npz'
    if checksum(archive)!=ARCHIVE or checksum(reference)!=table['source_cells_sha256']['reference']:
        raise ValueError('Hillside roof evidence differs from the accepted measured archive')
    origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
    if not np.array_equal(-origin,table['region_to_assembled_east_up_south_m']):
        raise ValueError('Hillside roof uses a different assembly origin')
    conv=place.with_name('conversion.json'); prior=conv.read_bytes(); before_sha=checksum(place)
    tree=ET.parse(place)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest']); meta=json.loads(value.text); scale=meta['metersPerStud']
    if scale!=.28 or json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('Hillside roof native place and conversion metadata differ')
    parts=meta['meshes']; geom=payload['Geometry']; arrays=children_by_name(geom)
    target=_source_nodes(meta)
    if target.keys()!={HOST,ROOF,WALL,PROXY} or tuple(target[n]['faces'] for n in (HOST,ROOF,WALL,PROXY))!=(2,2,194,12):
        raise ValueError('Hillside original building, roof, wall or proxy is missing or differs')

    def columns(info):
        return [col.astype(float) for col in geometry_columns(info,_native_blob(arrays[info['key']]))]

    def region(info):
        result=columns(info)
        result[0]=(result[0]+info['center'])*scale+origin
        return result

    old_roof=region(target[ROOF]); old_top=float(old_roof[0][:,:,1].max())
    old_wall=region(target[WALL]); old_base=region(target[HOST])[0][:,:,1].min()
    with np.load(archive) as data:
        roof=trimesh.Trimesh(data['roof_vertices_tile_m']+data['tile_to_region_m'],data['roof_faces'],process=False)
        collision=trimesh.Trimesh(data['collision_vertices_tile_m']+data['tile_to_region_m'],data['collision_faces'],process=False)
    if not collision.is_volume or abs(collision.bounds[0,1]-old_base)>.0002:
        raise ValueError('Hillside roof collision must retain its original watertight ground footprint')
    plan=_footprint(old_roof[0]); drift=plan.symmetric_difference(_footprint(roof.triangles)).area
    if abs(old_top-table['flat_native_roof_m'])>.002 or drift>.001:
        raise ValueError('Hillside source roof deviates from the fitted plan footprint')
    planes=_planes(table)
    roof_y=np.min(roof.vertices@planes[:,:3].T+planes[:,3],axis=1)
    if abs(roof_y-roof.vertices[:,1]).max()>.001:
        raise ValueError('Hillside roof planes disagree with the saved mesh')

    UV=old_roof[2].reshape(-1,2); xy=old_roof[0].reshape(-1,3)[:,[0,2]]
    A=np.c_[xy,np.ones(len(xy))]; uv_fit=np.linalg.lstsq(A,UV,rcond=None)[0]
    if np.max(abs(A@uv_fit-UV))>.002:
        raise ValueError('Original Hillside roof uses a discontinuous UV scheme')
    xy=roof.triangles.reshape(-1,3)[:,[0,2]]
    vertices=roof.triangles
    roof_attrs=[vertices,np.repeat(roof.face_normals[:,None,:],3,axis=1),
                (np.c_[xy,np.ones(len(xy))]@uv_fit).reshape(-1,3,2)]
    if len(old_roof)==4:
        if np.ptp(old_roof[3],axis=(0,1)).max()!=0:
            raise ValueError('Original Hillside roof has authored varying corner colors')
        roof_attrs.append(np.broadcast_to(old_roof[3][0,0],(len(vertices),3,4)))
    wall_attrs=_bend(old_wall,planes,old_top)
    bound=roof.edges_unique[np.bincount(roof.edges_unique_inverse)==1]
    top=wall_attrs[0].reshape(-1,3)
    gap=max(float(np.linalg.norm(top-corner,axis=1).min()) for corner in roof.vertices[np.unique(bound)])
    if gap>.002:
        raise ValueError(f'Hillside wall does not join all measured eave corners: {gap:.4f} m')

    staging=preview_document('Hillside 5 closed fitted roof',scale)
    _,_,packed_geometry,packed_images,packed=staging
    pack_node(np.eye(4),collision.copy().apply_translation(-origin),{},np.zeros(3),scale,
              packed_geometry,packed_images,packed,PROXY,'r00_c07')
    update,=packed['meshes']; raw=_native_blob(children_by_name(packed_geometry)[update['key']])
    patch={PROXY:({**update,'key':target[PROXY]['key'],'collisionProxy':True,'walkable':True},raw),
           ROOF:_stored(target[ROOF],roof_attrs,origin,scale,fixed_center=target[ROOF]['center']),
           WALL:_stored(target[WALL],wall_attrs,origin,scale,fixed_center=target[WALL]['center'])}
    for info,blob in patch.values():
        if not np.isfinite(geometry_columns(info,blob)[0]).all(): raise ValueError('Invalid Hillside packed geometry')
    for name,(info,blob) in patch.items():
        key=info['key']; geom.remove(arrays[key]); put_bytes(geom,key,blob)
        parts[parts.index(target[name])]=info

    # Warp only detailed upper fixtures that would otherwise cut through the fitted eave.
    kits={n['node'][4:]:n for n in parts if n['node'].startswith('Kit-')}
    warped=[]; retained=[]; added=[]
    def fixtures(layout):
        output=[]
        for row in layout:
            if row['feature']!=FEATURE:
                output.append(row); continue
            template=kits[row['kit']]; attrs=columns(template)
            dx,dz=row['along']; rotation=np.array([[dx,0,-dz],[0,1,0],[dz,0,dx]])
            size=np.array([row.get(key,1) for key in ('widthScale','heightScale','depthScale')])
            attrs[0]=(((attrs[0]+template['center'])*scale)*size)@rotation.T+row['xyz']+origin
            if attrs[0][:,:,1].max()<=ANCHOR:
                output.append(row); retained.append(row['id']); continue
            if attrs[0][:,:,1].min()<ANCHOR-.05:
                raise ValueError(f'Hillside fixture crosses the immutable low façade: {row["id"]}')
            attrs[1]=(attrs[1]/size)@rotation.T
            attrs[1]/=np.linalg.norm(attrs[1],axis=2,keepdims=True)
            key='hillside03-'+row['id']; node='r00_c07_'+FEATURE+'_measured_upper_'+row['id']
            if key in arrays: raise ValueError('Hillside fixture key already present')
            candidate=_bend(attrs,planes,old_top)
            ceiling=np.min(candidate[0]@planes[:,:3].T+planes[:,3],axis=2)
            if np.max(candidate[0][:,:,1]-ceiling)>.028:
                raise ValueError(f'Hillside fixture crosses measured eave: {row["id"]}')
            info,blob=_stored({**template,'node':node,'key':key,'tile':'r00_c07','walkable':False},candidate,origin,scale)
            put_bytes(geom,key,blob); added.append(info); warped.append(row['id'])
        return output

    recipe_value=_value(payload['LocalFacadePlacements']); recipe=json.loads(recipe_value.text)
    recipe['modules']=fixtures(recipe['modules']); recipe_value.text=json.dumps(recipe,separators=(',',':'))
    for item in children_by_name(payload['FacadeBatches']).values():
        field=_value(item); existing=json.loads(field.text); updated=fixtures(existing)
        if len(existing)!=len(updated): field.text=json.dumps(updated,separators=(',',':'))
    if len(warped)!=27 or len(retained)!=17:
        raise ValueError(f'Hillside expected upper/lower fixture counts differ: {len(warped)}/{len(retained)}')
    parts.extend(added)

    cells=np.load(reference); observed=cells[:,2]-table['old_minus_primary_datum_m']
    packed_roof, packed_blob=patch[ROOF]; decoded=(geometry_columns(packed_roof,packed_blob)[0].astype(float)+packed_roof['center'])*scale+origin
    before=mesh_heights(_mesh(old_roof[0]),cells[:,:2]); after=mesh_heights(_mesh(decoded),cells[:,:2])
    if not np.isfinite(after).all() or not np.isfinite(before).all() or len(cells)!=156:
        raise ValueError('Hillside measured roof did not cover the frozen independent cells')
    errors={label:{'mae_m':float(abs(test-observed).mean()),'p90_m':float(np.quantile(abs(test-observed),.9))}
            for label,test in (('before',before),('after',after))}
    if errors['after']['p90_m']>=.2 or errors['before']['p90_m']<1.0:
        raise ValueError('Hillside independent roof error does not match the selected fit')
    meta['triangles']=sum(info['faces'] for info in parts)
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conv,prior)
    assert json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))==meta
    assert checksum(place)==digest
    return {'feature':FEATURE,'input_place_sha256':before_sha,'place_sha256':digest,'archive_sha256':ARCHIVE,
            'mesh_triangles':{info['node']:info['faces'] for info,_ in patch.values()},'triangle_count':meta['triangles'],
            'mesh_parts':len(parts),'warped_placements':warped,'retained_placements':retained,
            'independent_lidar':{'samples':len(cells),**errors},'footprint_drift_m2':drift,'max_eave_wall_join_gap_m':gap,
            'collision_closed':True,'roof_height_navd88_m':[float(roof.bounds[0,1]),float(roof.bounds[1,1])],
            'scope':'Measured roof, connected top wall band, and upper fixtures. Existing material, base and low façade remain.'}


if __name__=='__main__':
    print(json.dumps(apply_hillside5(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).parent,
        Path('.cache/return-roofs-campus/w35894521-reference.npy')),indent=2))
