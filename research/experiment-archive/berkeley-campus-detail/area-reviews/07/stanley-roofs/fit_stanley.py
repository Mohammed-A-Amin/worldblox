"""Fit the two visible Stanley Hall decks independently on their native seams."""
import ast
import base64
import json
import mmap
from pathlib import Path
import re
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
import shapely
import trimesh

from audit_native_walls import read_manifest
from benchmark_native import geometry_columns, once, read
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json

here=Path(__file__).resolve().parent
root=here.parents[2]
build=root/(sys.argv[1] if len(sys.argv)>1 else 'ground-photo-campus-v12-verified')
place=once(build); origin=np.asarray(read_manifest(build)['assembled_origin_east_up_south_m'])
meta=read(place.with_name('conversion.json')); scale=meta['metersPerStud']
ids=('w24025051.0','w473598398')
source=ast.parse((root/'area-reviews/14/dwinelle-roof/fit_dwinelle.py').read_text())
exec(compile(ast.Module(body=[item for item in source.body if isinstance(item,ast.FunctionDef) and item.name in {'heights','triangulate','stats'}],type_ignores=[]),'roof fitting helpers','exec'))


def decode(file,info):
    token=b'<string name="Name">'+info['key'].encode()+b'</string>'
    start=file.find(token); end=file.find(b'</Item></Item>',start)
    if start<0 or end<start: raise ValueError(f'Cannot locate native Stanley node {info["node"]}')
    blob=base64.b64decode(b''.join(re.findall(rb'<string name="Value">([^<]+)</string>',file[start:end])),validate=True)
    return (geometry_columns(info,blob)[0].astype(float)+info['center'])*scale+origin


nodes={}
with place.open('rb') as stream,mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as data:
    for info in meta['meshes']:
        if not info.get('collisionProxy') and any(f'_{feature}_' in info['node'] for feature in ids) and (info['node'].endswith('-roof-finish') or info['node'].endswith('_building')):
            nodes[info['node']]=decode(data,info)


def full_mesh(points):
    v=points.reshape(-1,3)
    return trimesh.Trimesh(v,np.arange(len(v)).reshape(-1,3),process=False)


def footprint(mesh):
    return shapely.union_all(shapely.polygons(mesh.triangles[:,:,[0,2]]))

history={row['id']:row for row in read(Path('build/berkeley-release-replay/buildings.json'))['features']}
cache=Path('.cache/return-roofs-campus')
fits={}
fits_info={}
for feature in ids:
    host=f'r01_c06_{feature}_0_0_0_building'
    before=full_mesh(nodes[host+'-roof-finish']); outline=footprint(before); inner=outline.buffer(-.75)
    floor=float(nodes[host][:,:,1].min()); primary=cache/(feature+'-primary.npy'); reference=cache/(feature+'-reference.npy')
    a=np.load(primary); b=np.load(reference)
    observed_min=floor+5.0
    a=a[shapely.contains_xy(inner,*a[:,:2].T)&(a[:,2]>observed_min)]
    b=b[shapely.contains_xy(inner,*b[:,:2].T)&(b[:,2]>observed_min)]
    offset=history[feature]['independent_roof']['older_minus_primary_ground_m']
    if offset is None: raise ValueError('Stanley independent flight has no aligned datum')
    tri=triangulate(outline,a[:,:2]); uv,inv=np.unique(tri.reshape(-1,2).round(8),axis=0, return_inverse=True)
    stock=heights(before,uv,outline)
    value=LinearNDInterpolator(a[:,:2],a[:,2])(uv); distance,closest=cKDTree(a[:,:2]).query(uv)
    value=np.where(np.isfinite(value),value,a[closest,2]); weight=np.minimum(shapely.distance(outline.boundary,shapely.points(uv))/1.45,1)
    weight*=np.clip(1-(distance-1.1)/3.8,0,1)
    xyz=np.c_[uv[:,0],stock+(value-stock)*weight,uv[:,1]]
    faces=inv.reshape(-1,3); areas=shapely.area(shapely.polygons(xyz[faces][:,:,[0,2]]))
    roof=trimesh.Trimesh(xyz,faces[areas>1e-6],process=False);roof.remove_unreferenced_vertices()
    drift=outline.symmetric_difference(footprint(roof)).area
    assert drift<.002 and (roof.face_normals[:,1]>0).all()
    seam=roof.vertices[shapely.distance(outline.boundary,shapely.points(roof.vertices[:,[0,2]]))<.00001]
    wall_delta=abs(seam[:,1]-heights(before,seam[:,[0,2]],outline)).max()
    assert wall_delta<.0001
    observed=b[:,2]-offset
    score={k:stats(heights(mesh,b[:,:2],outline),observed) for k,mesh in (('before',before),('after',roof))}
    print(feature,score,len(roof.faces),float(wall_delta),flush=True)
    if score['after']['mae_m']>=score['before']['mae_m']*.80 or score['after']['p90_m']>=score['before']['p90_m']*.83:
        continue
    fits[feature+'_vertices']=roof.vertices;fits[feature+'_faces']=roof.faces
    fits_info[feature]={'source_roof_faces':len(before.faces),'old_height_range_navd88_m':before.bounds[:,1].tolist(),
        'new_height_range_navd88_m':roof.bounds[:,1].tolist(),'footprint_drift_m2':float(drift), 'wall_join_m':float(wall_delta),
        'primary_cells':len(a),'holdout':score,'ground_cutoff_m':observed_min,'reference_datum_offset_m':offset,
        'primary_sha256':checksum(primary),'reference_sha256':checksum(reference)}
assert fits_info
asset=here/'stanley-measured-roofs.npz'
np.savez_compressed(asset,**fits)
write_json(here/'stanley-evidence.json',{'input_place_sha256':checksum(place),'asset_sha256':checksum(asset),'origin':origin.tolist(),
    'decks':fits_info,'source_links':['https://regents.universityofcalifornia.edu/regmeet/nov09/gb5attach_old.pdf#page=41',
        'https://qb3.berkeley.edu/facilities/stanley-hall/','https://www.berkeley.edu/wp-content/uploads/2024/04/stanley.jpg'],
    'scope':'Two mapped Stanley Hall roof decks fitted to airborne surface observations. Measured roof seams and native façade remain.'})
