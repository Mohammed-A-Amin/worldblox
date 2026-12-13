"""Audit and fit a seam-preserving Dwinelle Hall roof from frozen planar LiDAR cells."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
import shapely
import trimesh

from audit_native_walls import read_manifest
from benchmark_native import once, read
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root/'area-reviews/47'))
from build_portal import payload_geometry

build=root/(sys.argv[1] if len(sys.argv)>1 else 'ground-photo-campus-v9-verified')
place=once(build); source=read_manifest(build); origin=np.asarray(source['assembled_origin_east_up_south_m'])
host='r03_c03_r18934_0_0_0_building'
roof_node=host+'-roof-finish'; walls=host+'-wall-finish'; proxy='Collision-'+host
nodes=payload_geometry(place,lambda name:name in {host,roof_node,walls,proxy})
old=nodes[roof_node].copy().apply_translation(origin)
assert len(old.faces)==61
outline=shapely.union_all(shapely.polygons(old.triangles[:,:,[0,2]]))
area=float(outline.area)
print('old area/range',area,old.bounds[:,1],flush=True)


def heights(mesh,points,outline):
    values=mesh_heights(mesh,points)
    missing=~np.isfinite(values)
    if missing.any():
        line=shapely.shortest_line(shapely.points(points[missing]),outline.buffer(-.00025))
        xy=shapely.get_coordinates(shapely.get_point(line,1))
        if np.linalg.norm(xy-points[missing],axis=1).max()>.002:
            raise ValueError('Dwinelle roof seam outside its known footprint')
        values[missing]=mesh_heights(mesh,xy)
    assert np.isfinite(values).all()
    return values


def triangulate(outline, measured):
    border=shapely.get_coordinates(shapely.segmentize(outline.boundary,1.25))
    cloud=np.unique(np.vstack([border,measured]),axis=0)
    faces=shapely.get_parts(shapely.delaunay_triangles(shapely.MultiPoint(cloud)))
    inside=shapely.covers(outline,faces)
    straddles=~inside&shapely.intersects(outline,faces)
    clipped=shapely.intersection(faces[straddles],outline)
    replacements=[part for polygon in clipped if polygon.area>1e-8 for part in shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))]
    combined=shapely.orient_polygons([*faces[inside],*replacements],exterior_cw=True)
    return np.asarray([np.asarray(face.exterior.coords)[:3] for face in combined])


def stats(prediction,observed):
    error=abs(prediction-observed)
    return {'samples':len(error),'mae_m':float(error.mean()),'p90_m':float(np.quantile(error,.90)),
            'within_half_m':int((error<=.5).sum())}

cache=Path('.cache/return-roofs-campus'); primary=cache/'r18934-primary.npy'; reference=cache/'r18934-reference.npy'
a=np.load(primary); b=np.load(reference)
inner=outline.buffer(-.75)
floor=nodes[host].bounds[0,1]+origin[1]
a=a[shapely.contains_xy(inner,*a[:,:2].T)&(a[:,2]>=floor+10)]
b=b[shapely.contains_xy(inner,*b[:,:2].T)]
terrain_ledger=read(Path('build/berkeley-release-replay/buildings.json'))
record=next(row for row in terrain_ledger['features'] if row['id']=='r18934')
offset=record['independent_roof']['older_minus_primary_ground_m']
assert offset is not None
b[:,2]-=offset
triangles=triangulate(outline,a[:,:2]); uv,id=np.unique(triangles.reshape(-1,2).round(8),return_inverse=True,axis=0)
base=heights(old,uv,outline)
fit=LinearNDInterpolator(a[:,:2],a[:,2])(uv)
near,near_index=cKDTree(a[:,:2]).query(uv)
fit=np.where(np.isfinite(fit),fit,a[near_index,2])
weight=np.minimum(shapely.distance(outline.boundary,shapely.points(uv))/1.8,1)
weight*=np.clip(1-(near-1.1)/3.2,0,1)
fit=base+(fit-base)*weight
points=np.c_[uv[:,0],fit,uv[:,1]]
indices=id.reshape(-1,3)
face_area=shapely.area(shapely.polygons(points[indices][:,:,[0,2]])); indices=indices[face_area>1e-6]
roof=trimesh.Trimesh(points,indices,process=False); roof.remove_unreferenced_vertices()
assert (roof.face_normals[:,1]>0).all()
mesh=shapely.union_all(shapely.polygons(roof.triangles[:,:,[0,2]])); drift=outline.symmetric_difference(mesh).area
assert drift<.001 and abs(shapely.area(shapely.polygons(roof.triangles[:,:,[0,2]])).sum()-mesh.area)<.003
boundary=shapely.distance(outline.boundary,shapely.points(roof.vertices[:,[0,2]]))<.00001
seam=float(abs(roof.vertices[boundary,1]-heights(old,roof.vertices[boundary][:,[0,2]],outline)).max())
assert seam<.0001
before=heights(old,b[:,:2],outline);after=heights(roof,b[:,:2],outline)
scores={'before':stats(before,b[:,2]),'after':stats(after,b[:,2])}
assert scores['after']['mae_m']<scores['before']['mae_m']*.7 and scores['after']['p90_m']<scores['before']['p90_m']*.8
print('scope',len(b),len(roof.faces),'fit',scores,'seam',seam,'primary',len(a),flush=True)
archive=here/'dwinelle-measured-roof.npz'
np.savez_compressed(archive,vertices=roof.vertices,faces=roof.faces)
write_json(here/'dwinelle-evidence.json',{'feature':'r18934','source_place_sha256':checksum(place),'origin':origin.tolist(),
    'roof_node':roof_node,'source_face_count':61,'target_face_count':len(roof.faces),'training_primary_planar_cells':len(a),
    'held_out_reference':scores,'heldout_datum_offset_m':offset,'footprint_drift_m2':float(drift),
    'seam_delta_m':seam,'asset_sha256':checksum(archive),'primary_cells_sha256':checksum(primary),'reference_cells_sha256':checksum(reference),
    'range_navd88_m':roof.bounds[:,1].tolist(),'source_roof_range_m':old.bounds[:,1].tolist(),
    'scope':'Reconstructed roof surface at the exact current Dwinelle mapping. Fitted to 2021 exposed returns. Preserves native walls, wall-top seam, façade and doors.'})
