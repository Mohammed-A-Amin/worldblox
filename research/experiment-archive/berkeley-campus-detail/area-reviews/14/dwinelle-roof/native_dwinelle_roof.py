"""Pack the survey-fitted Dwinelle roof on its exact V9 building and eave."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
import shapely
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

HOST='r03_c03_r18934_0_0_0_building'; ROOF=HOST+'-roof-finish'; WALL=HOST+'-wall-finish'; PROXY='Collision-'+HOST


def _pmesh(points):
    pts=points.reshape(-1,3)
    return trimesh.Trimesh(pts,np.arange(len(pts)).reshape(-1,3),process=False)


def _plan(triangles):
    polys=shapely.polygons(triangles[:,:,[0,2]])
    return shapely.union_all(polys[shapely.area(polys)>1e-10])


def _uvs(source, positions):
    old=source[0][:,:,[0,2]]
    # All source faces use one material. Interpolate UVs within each original
    # triangle, using nearest projection only on a numerical seam.
    xy=positions.reshape(-1,3)[:,[0,2]]
    result=np.empty((len(xy),2)); valid=np.zeros(len(xy),bool)
    candidates=shapely.polygons(old)
    lookup=shapely.STRtree(candidates)
    pair=lookup.query(shapely.points(xy),predicate='dwithin',distance=.00003)
    for choice in np.unique(pair[1]):
        ids=pair[0,pair[1]==choice]; ids=ids[~valid[ids]]
        if not len(ids): continue
        points=old[choice]; base=points[0]; edges=(points[1:]-base).T
        if abs(np.linalg.det(edges))<1e-10: continue
        factors=np.linalg.solve(edges,(xy[ids]-base).T).T
        uv=source[2][choice]
        result[ids]=uv[0]+factors@(uv[1:]-uv[0]);valid[ids]=True
    if not valid.all():
        raise ValueError('Measured Dwinelle roof vertices do not project into its original UV footprint')
    return result.reshape(-1,3,2)


def _volume(roof, original, baseline_roof, floor):
    """Keep the proxy's original plan, base and side footprint, moving only its top."""
    original=_pmesh(original); original.merge_vertices(digits_vertex=5)
    if original.volume<0: original.invert()
    if not original.is_volume or np.ptp(floor[:,:,1])>.001: return None
    top=original.triangles[original.face_normals[:,1]>.10]
    rest=original.triangles[(original.face_normals[:,1]<=.10)&(original.face_normals[:,1]>=-.10)]
    if len(top)!=len(baseline_roof) or np.ptp(rest[:,:,[0,2]],axis=1).max()<=.01: return None
    pair=cKDTree(top.mean(axis=1)).query(baseline_roof.mean(axis=1))
    if pair[0].max()>.001 or len(set(pair[1]))!=len(top): return None
    if not all(np.linalg.norm(left[:,None]-right[None,:],axis=2).min(axis=1).max()<.001
               for left,right in zip(baseline_roof,top[pair[1]])): return None
    floor_y=float(floor[:,:,1].mean())
    if abs(floor_y-original.bounds[0,1])>.001: return None
    edges=roof.edges_unique[np.bincount(roof.edges_unique_inverse)==1]
    oldplan=_plan(top); boundary=oldplan.boundary
    if shapely.distance(boundary,shapely.points(roof.vertices[np.unique(edges)][:,[0,2]])).max()>.002: return None
    n=len(roof.vertices); bottom=roof.vertices.copy();bottom[:,1]=floor_y
    faces=[roof.faces,(roof.faces+n)[:,::-1],np.c_[edges[:,0],edges[:,1],edges[:,1]+n],
           np.c_[edges[:,0],edges[:,1]+n,edges[:,0]+n]]
    new=trimesh.Trimesh(np.vstack((roof.vertices,bottom)),np.vstack(faces),process=True)
    new.fix_normals()
    return new if new.is_volume else None


def apply_dwinelle_roof(place, manifest, evidence, reference):
    place=Path(place); evidence=Path(evidence); reference=Path(reference)
    report=read(evidence/'dwinelle-evidence.json'); source_asset=evidence/'dwinelle-measured-roof.npz'
    origin=np.asarray(manifest['assembled_origin_east_up_south_m']); scale=.28
    if not np.array_equal(report['origin'],origin) or checksum(source_asset)!=report['asset_sha256'] or checksum(reference)!=report['reference_cells_sha256']:
        raise ValueError('Dwinelle roof source and registered geographic frame differ')
    source=checksum(place); sidecar=place.with_name('conversion.json'); prior=sidecar.read_bytes()
    tree=ET.parse(place); root=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(root)['WorldbloxPreview']); arrays=children_by_name(payload['Geometry'])
    value=_value(payload['manifest']); meta=json.loads(value.text)
    if json.loads(prior)!={'place':place.name,**meta} or meta['metersPerStud']!=scale:
        raise ValueError('Dwinelle roof requires a synchronized native archive')
    parts=meta['meshes']; selection={row['node']:row for row in parts if row['node'] in {HOST,WALL,ROOF,PROXY}}
    if selection.keys()!={HOST,WALL,ROOF,PROXY} or tuple(selection[n]['faces'] for n in (HOST,WALL,ROOF,PROXY))!=(61,4424,61,224):
        raise ValueError('Dwinelle original host geometry does not match its identified roof')

    def decode(name):
        info=selection[name]
        columns=[x.astype(float) for x in geometry_columns(info,_native_blob(arrays[info['key']]))]
        columns[0]=(columns[0]+info['center'])*scale+origin
        return columns

    original=decode(ROOF); metadata=selection[ROOF]
    with np.load(source_asset) as archive:
        mesh=trimesh.Trimesh(archive['vertices'],archive['faces'],process=False)
    original_plan=_plan(original[0]); plan=_plan(mesh.triangles)
    if original_plan.symmetric_difference(plan).area>.001 or not np.allclose(_pmesh(original[0]).bounds[:,1],report['source_roof_range_m'],rtol=0,atol=.001):
        raise ValueError('Dwinelle roof does not match the current footprint and native elevation range')
    edges=mesh.edges_unique[np.bincount(mesh.edges_unique_inverse)==1]
    border=mesh.vertices[np.unique(edges)]; nearest=_pmesh(original[0]); rays=mesh_heights(nearest,border[:,[0,2]])
    valid=np.isfinite(rays)
    if valid.sum()<150 or abs(border[valid,1]-rays[valid]).max()>.001:
        raise ValueError('Dwinelle roof candidate breaks the exact packed masonry seam')
    if len(original)!=3:
        raise ValueError('Unexpected native Dwinelle roof attribute layout')
    a=(mesh.triangles-origin)/scale-metadata['center']
    n=np.repeat(mesh.face_normals[:,None,:],3,axis=1)
    blob,counts=pack_corners([(a,'<f4'),(n,'<f4'),(_uvs(original,mesh.triangles),'<f4')])
    packed={**metadata,'faces':len(mesh.faces),'counts':counts}
    new_vertices=(geometry_columns(packed,blob)[0].astype(float)+packed['center'])*scale+origin
    new_roof=_pmesh(new_vertices)
    cells=np.load(reference); inside=shapely.contains_xy(original_plan.buffer(-.75),*cells[:,:2].T)
    observed=cells[inside,2]-report['heldout_datum_offset_m']
    predicted=mesh_heights(new_roof,cells[inside,:2]); expect=report['held_out_reference']['after']
    assert len(predicted)==expect['samples'] and np.isfinite(predicted).all()
    error=abs(predicted-observed); holdout={'samples':len(error),'mae_m':float(error.mean()),'p90_m':float(np.quantile(error,.9))}
    assert abs(holdout['mae_m']-expect['mae_m'])<.00003 and abs(holdout['p90_m']-expect['p90_m'])<.00003
    geom=payload['Geometry']
    geom.remove(arrays[metadata['key']]);put_bytes(geom,metadata['key'],blob)
    parts[parts.index(metadata)]=packed
    new_proxy=_volume(mesh,decode(PROXY)[0],original[0],decode(HOST)[0]); collision_count=None
    if new_proxy is not None:
        _,_,tmp,tex,stage=preview_document('Dwinelle collision roof',scale)
        pack_node(np.eye(4),new_proxy.copy().apply_translation(-origin),{},np.zeros(3),scale,tmp,tex,stage,PROXY,'r03_c03')
        # A Roblox collision chunk is split before convex decomposition. A
        # split open shell is less defensible than keeping the verified collider.
        if len(stage['meshes'])==1:
            pieces=children_by_name(tmp)
            old=selection[PROXY]; item,=stage['meshes']
            parts.remove(old); geom.remove(arrays[old['key']])
            put_bytes(geom,old['key'],_native_blob(pieces[item['key']]))
            parts.append({**item,'key':old['key'],'collisionProxy':True,'walkable':True})
            collision_count=item['faces']
    meta['triangles']=sum(info['faces'] for info in parts); value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    final=_publish(place,tree,meta,sidecar,prior)
    assert json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))==meta and checksum(place)==final
    return {**report,'input_place_sha256':source,'place_sha256':final,'mesh_parts':len(parts),'triangle_count':meta['triangles'],
            'mesh_triangles':{ROOF:len(mesh.faces)},'packed_independent_lidar':holdout,'collision_replacement_faces':collision_count,
            'collision_policy':'Exact base and plan with closed roof-matched proxy' if collision_count else 'Existing collision proxy retained; only the visual roof was replaced',
            'native_material_maps_preserved':packed['maps']}


if __name__=='__main__':
    print(json.dumps(apply_dwinelle_roof(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).parent,
                           Path('.cache/return-roofs-campus/r18934-reference.npy')),indent=2))
