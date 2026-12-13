"""Reuse surveyed roof reconstruction across campus while holding eaves and materials fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns, once, read
from hertz_shell import HERE, measured_samples, plane_triangles, score, triangle_plan
from native_doe_north_portico import _native_blob, _publish, _verify_mesh
from roof_tones import package
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

sys.path.insert(0,str(HERE.parent/'14/dwinelle-roof'))
from native_dwinelle_roof import _uvs


# Longstanding structures with known named footprints. Photo-detailed roof
# patches and structures built during or after either flight stay out of the batch.
TARGETS = {'r18935','w24024682','w24024502','w24024351','w24025040','w24024680',
           'w24025028','w24025448','w24024670','w24025034','w24025035','w24026114'}
SOURCES=[
    'https://www.fisheries.noaa.gov/inport/item/71712/full-list',
    'https://www.fisheries.noaa.gov/inport/item/58957',
]


def mesh_from_xyz(xyz):
    v=xyz.reshape(-1,3)
    return trimesh.Trimesh(v,np.arange(len(v)).reshape(-1,3),process=False)


def limit_surface_gradient(points, faces, height, boundary, perimeter_height, grade=1.55):
    """Limit unsupported steep changes while retaining the native wall-top seam."""
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges.T
    cost = np.linalg.norm(points[a] - points[b], axis=1) * grade
    n = len(points)

    def envelope(values, seeds):
        # A single extra vertex supplies a different initial cost at each seed.
        # The shifted costs stay nonnegative, as required by Dijkstra.
        offset = values[seeds].min() - 1
        values = values[seeds] - offset
        graph = coo_matrix((
            np.r_[cost, cost, values],
            (np.r_[a, b, np.full(len(seeds), n)], np.r_[b, a, seeds]),
        ), shape=(n + 1, n + 1)).tocsr()
        return dijkstra(graph, indices=n)[:n] + offset

    seeds = np.flatnonzero(boundary)
    minimum = -envelope(-perimeter_height, seeds)
    maximum = envelope(perimeter_height, seeds)
    if np.any(minimum > maximum + .00001):
        return None, 'native eaves exceed the smooth roof slope'
    all_points = np.arange(n)
    upper = -envelope(-height, all_points)
    lower = envelope(height, all_points)
    candidate = np.clip((upper + lower) * .5, minimum, maximum)
    candidate[boundary] = perimeter_height[boundary]
    return candidate, None


def fit(where, cap_steep=False):
    fid,name,row,blob,origin,datum=where
    old=[array.astype(float) for array in geometry_columns(row,blob)]
    old[0]=(old[0]+row['center'])*.28+origin
    skin=mesh_from_xyz(old[0])
    outline=triangle_plan(old[0])
    if outline.geom_type!='Polygon' or outline.area<110:
        return name, 'noncontiguous or small measured scope'
    inner=outline.buffer(-.55)
    a, sha_a=measured_samples(fid,'primary')
    b, sha_b=measured_samples(fid,'reference')
    a=a[shapely.contains_xy(inner,*a[:,:2].T)&(a[:,3]<.18)&(a[:,4]<1.)]
    b=b[shapely.contains_xy(inner,*b[:,:2].T)&(b[:,3]<.18)&(b[:,4]<1.)]
    if min(len(a),len(b))<140 or len(a)/outline.area<.35:
        return name, f'limited independent roof support {len(a)}, {len(b)}'
    h0=mesh_heights(skin,b[:,:2])
    ref=b[:,2]-datum
    keep=np.isfinite(h0)
    if keep.mean()<.99:
        return name, 'source roof misses its own reference positions'
    b,h0,ref=b[keep],h0[keep],ref[keep]
    error0=abs(h0-ref)
    if error0.mean()<.23:
        return name, 'stock roof stays within 23 cm MAE'
    xmin,zmin,xmax,zmax=outline.bounds
    x,z=np.meshgrid(np.arange(xmin,xmax,1.10),np.arange(zmin,zmax,1.10))
    grid=np.c_[x.ravel(),z.ravel()]
    grid=grid[shapely.contains_xy(inner,*grid.T)]
    faces=shapely.orient_polygons(plane_triangles(outline,grid),exterior_cw=True)
    xy=np.array([np.asarray(face.exterior.coords)[:3] for face in faces if face.area>1e-7])
    points, index=np.unique(xy.reshape(-1,2).round(7),return_inverse=True,axis=0)
    base=mesh_heights(skin,points)
    if not np.isfinite(base).all():
        missing=~np.isfinite(base)
        projection=shapely.shortest_line(shapely.points(points[missing]),outline.buffer(-.00015))
        xy_inside=shapely.get_coordinates(shapely.get_point(projection,1))
        if len(xy_inside)!=missing.sum() or np.linalg.norm(xy_inside-points[missing],axis=1).max()>.002:
            return name, 'unstable source roof boundary'
        base[missing]=mesh_heights(skin,xy_inside)
    if not np.isfinite(base).all():
        return name, 'unstable source roof eave heights'
    fit=LinearNDInterpolator(a[:,:2],a[:,2])(points)
    distance,closest=cKDTree(a[:,:2]).query(points)
    fit=np.where(np.isfinite(fit),fit,a[closest,2])
    wall_distance=shapely.distance(outline.boundary,shapely.points(points))
    blend=np.minimum(wall_distance/1.4,1)*np.clip(1-(distance-.85)/1.8,0,1)
    height=base+(fit-base)*blend
    if cap_steep:
        height, issue = limit_surface_gradient(points, index.reshape(-1, 3), height, wall_distance < 1e-6, base)
        if issue:
            return name, issue
    verts=np.c_[points[:,0],height,points[:,1]]
    roof=trimesh.Trimesh(verts,index.reshape(-1,3),process=False)
    if (roof.face_normals[:,1]<=0.).any() or len(roof.faces)>12000:
        return name,'unstable slopes or native triangle budget'
    drift=outline.symmetric_difference(triangle_plan(roof.triangles)).area
    if drift>.004:
        return name,'roof footprint drift'
    delta=abs(base-height)
    seam=float(delta[wall_distance<1e-6].max())
    if seam>.00001:
        return name,'roof moves an existing wall-top seam'
    if float(np.quantile(abs(roof.face_normals[:,1]),.05))<.29:
        return name,'unsupported steep spikes'
    try:
        after=score(b[:,:2],ref,[roof])
    except ValueError as exc:
        return name,str(exc)
    before={'samples':len(error0),'mae_m':float(error0.mean()),'p90_m':float(np.quantile(error0,.9))}
    if (after['mae_m']>min(.34,before['mae_m']*.65)
            or after['p90_m']>min(.7,before['p90_m']*.72)):
        return name,{'before':before,'after':after,'status':'holdout threshold'}
    newxyz=(roof.triangles-origin)/.28-row['center']
    normals=np.repeat(roof.face_normals[:,None,:],3,axis=1)
    try:
        uv=_uvs(old,roof.triangles)
    except ValueError as exc:
        return name,str(exc)
    blob_out, counts=pack_corners([(newxyz,'<f4'),(normals,'<f4'),(uv,'<f4')])
    packed_row={**row,'counts':counts,'faces':len(roof.faces)}
    xyz=(geometry_columns(packed_row,blob_out)[0].astype(float)+row['center'])*.28+origin
    packed=score(b[:,:2],ref,[mesh_from_xyz(xyz)])
    if abs(packed['mae_m']-after['mae_m'])>.00004:
        return name,'packed holdout error drifted'
    receipt={'feature':fid,'name':name,'node':row['node'],'source_buffer':sha256(blob).hexdigest(),
             'primary_cells':len(a),'primary_sha256':sha_a,'reference_sha256':sha_b,
             'earlier_minus_primary_ground_m':datum,'independent_roof':{'before':before,'after':packed},
             'slope_capped_surface':cap_steep,'plan_delta_m2':drift,'seam_delta_m':seam,'native_triangles':[row['faces'],len(roof.faces)]}
    return name,(packed_row,blob_out,receipt)


def process(build, publish):
    place=once(build)
    tree,payload,value,meta=package(place)
    conv=place.with_name('conversion.json')
    prior=conv.read_bytes()
    if json.loads(prior)!={'place':place.name,**meta} or meta['metersPerStud']!=.28:
        raise ValueError('The selected campus archive and sidecar must match')
    root=read(build/'Rebuilt/geometry/manifest.json')
    origin=np.array(root['assembled_origin_east_up_south_m'])
    bldgs={row['id']:row for row in root['features']}
    ledger=read(Path('build/berkeley-release-replay/buildings.json'))
    offsets={row['id']:row.get('independent_roof',{}).get('older_minus_primary_ground_m')
             for row in ledger['features']}
    arrays=children_by_name(payload['Geometry'])
    tasks=[]
    for row in meta['meshes']:
        if not row['node'].endswith('_building-roof-finish'):
            continue
        fid=row['node'].split('_')[2]
        if fid in TARGETS and offsets.get(fid) is not None and len(row['counts'])==3:
            tasks.append((fid,bldgs[fid]['name'],row,_native_blob(arrays[row['key']]),origin,offsets[fid]))
    if len(tasks)!=len(TARGETS):
        raise ValueError('Some targeted roofs no longer have a unique compatible native source')
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(fit,tasks))
    accepted={}
    rejected={}
    for name,result in results:
        if isinstance(result,tuple):
            row,blob,report=result
            _verify_mesh(row,blob,meta)
            accepted[row['key']]=(row,blob,report)
            print(name,report['independent_roof'],flush=True)
        else:
            rejected[name]=result
            print(name,result,flush=True)
    if not accepted:
        raise ValueError('No surveyed roofs cleared the independent holdout')
    evidence={'input_place_sha256':checksum(place),'sources':SOURCES,
              'accepted':[item[2] for item in accepted.values()],'held':rejected,
              'scope':'Measured visual roof surface. Existing materials, wall eaves and collision proxies are retained.'}
    if publish:
        for key, item in accepted.items():
            payload['Geometry'].remove(arrays[key])
            put_bytes(payload['Geometry'],key,item[1])
        meta['meshes']=[accepted[row['key']][0] if row['key'] in accepted else row for row in meta['meshes']]
        meta['triangles']=sum(row['faces'] for row in meta['meshes'])
        value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
        evidence['place_sha256']=_publish(place,tree,meta,conv,prior)
        _, pack, _, actual=package(place)
        live=children_by_name(pack['Geometry'])
        if actual!=meta or any(_native_blob(live[key])!=blob for key,(_,blob,_) in accepted.items()):
            raise ValueError('Native roof changes did not survive reopening')
    return evidence


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('build',type=Path)
    cli.add_argument('receipt',type=Path)
    cli.add_argument('--publish',action='store_true')
    cfg=cli.parse_args()
    write_json(cfg.receipt,process(cfg.build,cfg.publish))
