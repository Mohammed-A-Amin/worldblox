"""Reveal existing western stair treads where the 2021 survey supports relief."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
import shapely

from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import geometry_columns, load_place, once, read
from merge_checked_native import field, open_mapping, packed_group, serialized, write_with_edits
from probe import BASE, ROOT, WAYS, FLIGHTS
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

NODE = 'r02_c09_ground'
DEST = ROOT/'Berkeley - Stadium Hill Western Stairs.rbxlx'
FROZEN_SHA = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'


def surfaces(packed, origin, index, owner):
    payload, _, blobs, _, _ = packed
    rows = furniture_free_geometry(payload, blobs, origin, index)[owner]
    scale = payload['metersPerStud']
    return {k:tile_surfaces(v,blobs,origin,scale) for k,v in rows.items()}


def subdivision(columns, outline, cells, route, points):
    positions = columns[0]
    flat = positions[:,:,[0,2]]
    upward = np.cross(positions[:,1]-positions[:,0], positions[:,2]-positions[:,0])[:,1] > 1e-8
    lo, hi = np.asarray(outline.bounds).reshape(2,2)
    indices = np.flatnonzero(upward & (flat.max(axis=1)>lo).all(axis=1) & (flat.min(axis=1)<hi).all(axis=1))
    pieces = []
    for i in indices:
        tri = shapely.Polygon(flat[i])
        if tri.intersection(outline).area < 1e-10:
            continue
        inside = [tri.intersection(cells.geometries[j]) for j in cells.query(tri,predicate='intersects')]
        outside = tri.difference(outline)
        polygons = [p for g in [*inside,outside] for p in shapely.get_parts(g) if p.geom_type=='Polygon' and p.area>1e-10]
        faces = shapely.orient_polygons(shapely.get_parts(shapely.constrained_delaunay_triangles(polygons)),exterior_cw=True)
        triangles = np.asarray([np.asarray(face.exterior.coords)[:3] for face in faces])
        if abs(float(shapely.area(faces).sum())-tri.area)>1e-7:
            raise ValueError('Terrain subdivision dropped surface area')
        xy = flat[i]
        weights = (triangles-xy[0]) @ np.linalg.inv(xy[1:]-xy[0])
        barycentric = np.concatenate([1-weights.sum(axis=-1,keepdims=True),weights],axis=-1)
        pieces.append((i,triangles,[barycentric@c[i] for c in columns]))
    if not pieces:
        return
    queries = np.concatenate([t.reshape(-1,2) for _,t,_ in pieces])
    pitch = mesh_heights(route, queries)
    boundary = shapely.distance(shapely.points(queries),outline.boundary)
    edge = np.where(shapely.contains_xy(outline,*queries.T), np.clip(boundary/.14,0,1),0)
    distance, near = cKDTree(points[:,:2]).query(queries,k=5)
    gain = np.median(points[near,2],axis=1)
    support = np.clip((gain-.012)/.06,0,1)*np.clip((.8-distance[:,2])/.40,0,1)
    edits = []
    offset = 0
    for i,triangles,sub in pieces:
        n = triangles.shape[0]*3
        sl = slice(offset,offset+n)
        offset += n
        gap = sub[0][:,:,1]-pitch[sl].reshape(-1,3)
        # Ramp in only where both the model and ground returns support tread exposure.
        moved = np.where(np.isfinite(gap), np.clip(gap+.12,0,.95)*np.clip((gap-.015)/.075,0,1),0)
        moved *= (edge[sl]*support[sl]).reshape(-1,3)
        if moved.max()<1e-8:
            continue
        sub[0][:,:,1] -= moved
        normals = np.cross(sub[0][:,1]-sub[0][:,0],sub[0][:,2]-sub[0][:,0])
        magnitudes = np.linalg.norm(normals,axis=1)
        changed = moved.max(axis=1)>1e-8
        sub[1][changed] = np.repeat((normals[changed]/magnitudes[changed,None])[:,None],3,axis=1)
        edits.append((i,sub,float(moved.max())))
    if edits:
        keep = np.ones(len(flat),dtype=bool)
        keep[[i for i,_,_ in edits]] = False
        return [np.concatenate([c[keep],*[sub[j] for _,sub,_ in edits]]) for j,c in enumerate(columns)], len(edits), max(e[2] for e in edits)


def metrics(f, model):
    line = f.centerline
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line,np.arange(1,line.length,2.)))
    ground, route = [mesh_heights(model[k],xy) for k in ('ground','route')]
    surveys = {}
    for flight in FLIGHTS:
        pts = np.load(ROOT/f'{f.id}-{flight}.npy')[:,:3]
        g, t = [mesh_heights(model[k],pts[:,:2]) for k in ('ground','route')]
        error = abs(np.fmax(g,t)-pts[:,2])
        assert np.isfinite(g).all() and np.isfinite(t).all()
        surveys[flight] = {'matched':len(pts),'buried':int((g>t+.02).sum()),
                           'mae_m':float(error.mean()),'p90_m':float(np.quantile(error,.9))}
    return {'positions':len(xy),'buried':int((ground>route+.02).sum()),
            'ground_minus_route_m':(ground-route).tolist(),'surveys':surveys}


def main():
    base = once(BASE).resolve()
    assert checksum(base)==FROZEN_SHA
    manifest = read(BASE/'Rebuilt/geometry/manifest.json')
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    _, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
    assert frozen['responses_sha256']==read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
    targets = {f.id:f for f in scenery.features if f.id in WAYS and f.kind=='steps'}
    stairs = shapely.union_all([f.centerline.buffer(.48*f.geometry.area/f.centerline.length,cap_style='flat') for f in targets.values()])
    protected = [f for f in scenery.features if f.kind in ('steps','road','bridge') and f.id not in WAYS
                 and f.geometry.distance(stairs)<1.5]
    outline = stairs.difference(shapely.union_all([f.geometry.buffer(.06) for f in protected]))
    lo, hi = np.asarray(outline.bounds).reshape(2,2)
    xx,zz = np.meshgrid(np.arange(lo[0],hi[0],.25),np.arange(lo[1],hi[1],.25))
    boxes = shapely.box(xx.ravel(),zz.ravel(),xx.ravel()+.25,zz.ravel()+.25)
    patches = shapely.intersection(boxes[shapely.intersects(boxes,outline)],outline)
    cells = shapely.STRtree(patches[shapely.area(patches)>1e-10])
    packed = load_place(base)
    tiles = list(grid.tiles())
    owner = next(i for i,t in enumerate(tiles) if t.key=='r02_c09')
    index = shapely.STRtree([t.polygon for t in tiles])
    old = surfaces(packed,origin,index,owner)
    fit = np.concatenate([np.load(ROOT/f'{way}-{FLIGHTS[0]}.npy')[:,:3] for way in sorted(WAYS)])
    ground, tread = [mesh_heights(old[k],fit[:,:2]) for k in ('ground','route')]
    fit[:,2] = abs(ground-fit[:,2])-abs(tread-fit[:,2])
    before = {way:metrics(f,old) for way,f in targets.items()}
    edits, changes = [], []
    scale = packed[0]['metersPerStud']
    with open_mapping(base) as mapping:
        start,end,metadata = field(mapping,'manifest')
        for row in metadata['meshes']:
            if row['node']!=NODE:
                continue
            columns = geometry_columns(row,packed[2][row['key']])
            columns[0] = (columns[0].astype(float)+row['center'])*scale+origin
            result = subdivision(columns,outline,cells,old['route'],fit)
            if result is None:
                continue
            cols, changed, lowered = result
            cols[0] = (cols[0]-origin)/scale-row['center']
            binary, counts = pack_corners(list(zip(cols,('<f4','<f4','<f4','u1')[:len(cols)],strict=True)))
            changes.append({'key':row['key'],'faces_before':row['faces'],'faces_after':len(cols[0]),
                            'source_faces_split':changed,'max_lowering_m':lowered})
            row.update(faces=len(cols[0]),counts=counts)
            xml = ET.Element('folder')
            put_bytes(xml,row['key'],binary)
            a,b = packed_group(mapping,'Geometry',row['key'])
            edits.append((a,b,ET.tostring(xml[0],encoding='utf-8')))
        assert changes
        metadata['triangles'] = sum(r['faces'] for r in metadata['meshes'])
        write_with_edits(mapping,DEST,[*edits,(start,end,serialized(metadata))])

    patch = load_place(DEST)
    assert packed[1]==patch[1] and packed[3:]==patch[3:]
    assert packed[2].keys()==patch[2].keys()
    changed_keys = {k for k in packed[2] if packed[2][k]!=patch[2][k]}
    assert changed_keys=={r['key'] for r in changes}
    first, last = [dict(p[0]) for p in (packed,patch)]
    for data in (first,last):
        del data['triangles']
        data['meshes'] = [r for r in data['meshes'] if r['key'] not in changed_keys]
    assert first==last
    new = surfaces(patch,origin,index,owner)
    after = {way:metrics(f,new) for way,f in targets.items()}
    control_ways = [*protected,next(f for f in scenery.features if f.id=='w1013176568' and f.kind=='steps')]
    controls = []
    for f in control_ways:
        for part in shapely.get_parts(f.centerline.intersection(tiles[owner].polygon)):
            if part.geom_type!='LineString':
                continue
            positions = shapely.line_interpolate_point(part,np.arange(.06,part.length,.12))
            controls.extend(shapely.get_coordinates(positions))
    boundary_probes = np.column_stack((xx.ravel(),zz.ravel()))+.125
    outside = (shapely.distance(shapely.points(boundary_probes),outline)<.75)
    outside &= ~shapely.contains_xy(outline,*boundary_probes.T)
    controls = np.concatenate([controls,boundary_probes[outside]])
    displacement = abs(mesh_heights(old['ground'],controls)-mesh_heights(new['ground'],controls))
    results = {'status':'candidate','before':before,'after':after,'changed_meshes':changes,
               'control_count':len(controls),'max_control_ground_displacement_m':float(np.nanmax(displacement)),
               'finite_ground_control_count':int(np.isfinite(displacement).sum()),
               'outline_area_m2':float(outline.area),'changed_packed_geometry_keys':sorted(changed_keys)}
    write_json(ROOT/'readback.json',results)
    for way in targets:
        print(way,before[way]['buried'],after[way]['buried'],before[way]['surveys'],after[way]['surveys'],flush=True)
        assert after[way]['buried'] < before[way]['buried']
        for flight in FLIGHTS:
            assert after[way]['surveys'][flight]['mae_m'] < before[way]['surveys'][flight]['mae_m']
    assert np.isfinite(displacement).all() and np.max(displacement)<1e-4
    results.update(status='verified', tile='r02_c09', baseline_sha256=FROZEN_SHA,
                   existing_treads_unchanged=True, osm_tread_counts={w:read(ROOT/'observations.json')[w]['existing_estimated_step_count'] for w in sorted(WAYS)},
                   evidence_sources={'v19_audit':str(BASE/'V19 Route centerline audit.json'),
                       'generation_sources':str(BASE/'Rebuilt/geometry/sources.json'),
                       'osm':[f'https://www.openstreetmap.org/way/{w[1:]}' for w in sorted(WAYS)],
                       'surveys':[f'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{flight}/ept.json' for flight in FLIGHTS]},
                   limitations=['Survey returns are non-withheld class 2 in the inner 70% of the mapped width, matched in XY to packed surfaces.',
                                '2021 return heights inform the relief mask. 2018 returns are validation only.',
                                'No field-verified step counts or Studio play test. Junction buffers and low-confidence bands can retain burial.',
                                'Adjacent paving and North Stairs paving are byte-identical. Terrain controls include North Stairs and protected neighboring route centerlines.'])
    results['merge_spec'] = {'key':'stadium-hill-western-stairs-terrain-relief','baseline':str(base),
                             'patch':str(DEST.resolve()),'patch_sha256':checksum(DEST),'nodes':'^r02_c09_ground$'}
    write_json(ROOT/'receipt.json',results)


if __name__=='__main__':
    main()
