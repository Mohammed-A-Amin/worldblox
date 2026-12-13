"""Reveal the measured Memorial Glade stair within their existing mapped tread footprint."""
from pathlib import Path
import xml.etree.ElementTree as ET
from audit_native_routes import sample_routes

import numpy as np
import shapely
from shapely import box
import trimesh

from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import geometry_columns, load_place, once, read
from merge_checked_native import field, open_mapping, packed_group, serialized, write_with_edits
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

ROOT = Path(__file__).parent.resolve()
BASE = ROOT.parents[1] / 'ground-photo-campus-v19-verified'
DEST = ROOT / 'Berkeley - Memorial Glade stair Reopened.rbxlx'
TILE = 'r01_c04'
WAY = 'w184900408'
CENTER_FRACTION = .40


def face_mesh(positions):
    verts = positions.reshape(-1, 3)
    return trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1,3), process=False)


def native_arrays(packed):
    payload, _, blobs, _, _ = packed
    layer = furniture_free_geometry(payload, blobs, ORIGIN, INDEX)[OWNER]
    return {
        'ground': tile_surfaces(layer['ground'], blobs, ORIGIN, SCALE),
        'paving': tile_surfaces(layer['route'], blobs, ORIGIN, SCALE),
        'rows': [r for r in layer['ground'] if r['node'] == TILE+'_ground'],
    }


def measures(donor, centers, older, newer):
    earth = mesh_heights(donor['ground'], centers)
    stairs = mesh_heights(donor['paving'], centers)
    if not np.isfinite(stairs).all():
        raise ValueError('Mapped stair tread is not present across every validation lane')
    true_error = {}
    for label, pts in [('older', older), ('newer', newer)]:
        y = np.fmax(mesh_heights(donor['ground'], pts[:,:2]),
                    mesh_heights(donor['paving'], pts[:,:2]))
        true_error[label] = {'returns':len(pts), 'mean_absolute_error_m':float(np.mean(abs(y-pts[:,2])))}
    return {'height_observations':true_error, 'lane_probes':len(centers),
            'earth_above_treads_over_2cm':int((earth > stairs+.02).sum())}, earth


def triangle_cells(xy, patches):
    tri = shapely.Polygon(xy)
    interior = [tri.intersection(patches.geometries[i]) for i in patches.query(tri, predicate='intersects')]
    if not sum(p.area for p in interior) > 1e-9:
        return None
    exterior = tri.difference(OUTLINE)
    parts = [p for g in [*interior, exterior] for p in shapely.get_parts(g)
             if p.geom_type == 'Polygon' and p.area > 1e-10]
    out = shapely.orient_polygons(shapely.get_parts(shapely.constrained_delaunay_triangles(parts)),
                                 exterior_cw=True)
    return np.array([np.asarray(face.exterior.coords)[:3] for face in out])


def sculpt(cols, layout, donor):
    positions = cols[0]
    longitudinal = (positions[:,:,[0,2]]-START) @ AXES.T
    bounds = np.asarray(OUTLINE.bounds).reshape(2, 2)
    span_a, span_b = bounds
    selected = np.all(longitudinal.min(axis=1) <= span_b, axis=1)
    selected &= np.all(longitudinal.max(axis=1) >= span_a, axis=1)
    up = np.cross(positions[:,1]-positions[:,0],positions[:,2]-positions[:,0])[:,1] > 1e-8
    untouched = []
    rebuilt = []
    changed = []
    for i in np.flatnonzero(selected & up):
        tri = triangle_cells(longitudinal[i], layout)
        if tri is None:
            continue
        xy = longitudinal[i]
        w = (tri-xy[0]) @ np.linalg.inv(xy[1:]-xy[0])
        weights = np.concatenate([1-w.sum(axis=-1,keepdims=True),w],axis=-1)
        sub = [weights@c[i] for c in cols]
        old = sub[0][:,:,1].copy()
        station, lateral = tri.transpose(2, 0, 1)
        support = np.interp(station, donor[0], donor[1]) - .12
        feather = np.minimum.reduce((station/.12,(LENGTH-station)/.12,
                                    (WIDTH/2-abs(lateral))/(WIDTH*(.5-CENTER_FRACTION))))
        boundary_distance = shapely.distance(shapely.points(tri.reshape(-1,2)),OUTLINE.boundary).reshape(old.shape)
        moved = np.clip(old-support,0,3.5)*np.clip(np.minimum(feather,boundary_distance/.12),0,1)
        if moved.max() <= 1e-5:
            continue
        sub[0][:,:,1] -= moved
        normals = np.cross(sub[0][:,1]-sub[0][:,0],sub[0][:,2]-sub[0][:,0])
        normal_len = np.linalg.norm(normals,axis=1)
        good = normal_len > 1e-10
        sub[1] = np.repeat((normals/np.maximum(normal_len[:,None],1e-10))[:,None],3,axis=1)
        rebuilt.append([c[good] for c in sub])
        changed.append(i)
    if not changed:
        return None
    keep = np.ones(len(positions), dtype=bool)
    keep[changed] = False
    untouched = [c[keep] for c in cols]
    return [np.concatenate([original,*[c[j] for c in rebuilt]])
            for j,original in enumerate(untouched)], len(changed)


def replay(source):
    expected = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
    assert checksum(source) == expected

    global ORIGIN, SCALE, OWNER, INDEX, START, AXES, WIDTH, OUTLINE, LENGTH
    manifest = read(BASE/'Rebuilt/geometry/manifest.json')
    ORIGIN = np.asarray(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    tiles = list(grid.tiles())
    OWNER = next(i for i,tile in enumerate(tiles) if tile.key==TILE)
    INDEX = shapely.STRtree([tile.polygon for tile in tiles])
    scenery = load_map(grid, Path('.cache/osm'), building_passages=True)[1]
    feature = next(f for f in scenery.features if f.id==WAY and f.kind=='steps')
    START, end = np.asarray(feature.centerline.coords)
    LENGTH = feature.centerline.length
    WIDTH = feature.geometry.area / LENGTH
    count = _stair_count(feature)
    axis = (end-START)/LENGTH
    AXES = np.array([axis,axis[::-1]*[-1,1]])
    OUTLINE = box(0,-WIDTH/2,LENGTH,WIDTH/2)
    limits = np.unique(np.r_[0,.12,(np.arange(count)+.5)*LENGTH/count,LENGTH-.12,LENGTH])
    edge = WIDTH*np.array([-.5,-CENTER_FRACTION,0,CENTER_FRACTION,.5])
    layout = shapely.STRtree([box(a,c,b,d) for a,b in zip(limits, limits[1:]) for c,d in zip(edge,edge[1:])])
    packed = load_place(source)
    SCALE = packed[0]['metersPerStud']
    old = native_arrays(packed)
    mids = (np.arange(count)+.5)*LENGTH/count
    y = mesh_heights(old['paving'], np.c_[mids,np.zeros(count)]@AXES+START)
    if not np.isfinite(y).all():
        raise ValueError('Incomplete old treads')
    donor = mids,y
    lanes = (np.array([(x,w) for x in np.linspace(.4,LENGTH-.4,180)
             for w in [-.34*WIDTH,0,.34*WIDTH]]) @ AXES + START)
    outside = (np.array([(x,w) for x in np.linspace(.4,LENGTH-.4,85)
               for w in [-.75*WIDTH,.75*WIDTH]]) @ AXES + START)
    flights = ('USGS_LPC_CA_NoCAL_Wildfires_B5b_2018','CA_AlamedaCo_3_2021')
    old_pts,new_pts = [np.load(ROOT/f'{WAY}-{k}.npy') for k in flights]
    routes, points = sample_routes(scenery)
    idx = np.cumsum([0,*[length for _,length in routes]])
    audit_points = next(points[idx[i]:idx[i+1]] for i,(route,_) in enumerate(routes) if route.id==WAY)
    adjacent = np.concatenate([points[idx[i]:idx[i+1]] for i,(route,_) in enumerate(routes)
                              if route.id!=WAY and route.centerline.distance(feature.centerline)<20])
    adjacent = adjacent[shapely.contains_xy(tiles[OWNER].polygon, *adjacent.T)]
    outside = np.concatenate([outside, adjacent])
    intersecting_routes = [route.id for route,_ in routes if route.id!=WAY
                           and route.geometry.intersection(feature.geometry).area>.001]
    print('nearby intersecting route footprints',intersecting_routes, flush=True)
    from shapely.affinity import affine_transform
    protected = shapely.union_all([route.geometry for route,_ in routes if route.id in intersecting_routes])
    transform = [*AXES.ravel(), *(-AXES@START)]
    guard = affine_transform(protected,transform)
    OUTLINE = OUTLINE.difference(guard)
    layout = shapely.STRtree([p for cell in layout.geometries for p in shapely.get_parts(cell.intersection(OUTLINE))
                              if p.geom_type=='Polygon' and p.area>1e-9])
    print('editable footprint area',OUTLINE.area,'m²',flush=True)
    audit_before, _ = measures(old,audit_points,old_pts,new_pts)
    first, _ = measures(old,lanes,old_pts,new_pts)
    edits, affected = [], []
    with open_mapping(source) as mmap:
        lo,hi,payload = field(mmap,'manifest')
        rows = {r['key']:r for r in payload['meshes']}
        for row in old['rows']:
            blob = packed[2][row['key']]
            cols = geometry_columns(row,blob)
            cols[0] = (cols[0].astype(float)+row['center'])*SCALE + ORIGIN
            modified = sculpt(cols,layout,donor)
            if modified is None:
                continue
            new,n_faces = modified
            new[0] = (new[0]-ORIGIN)/SCALE-row['center']
            binary,counts = pack_corners(list(zip(new,('<f4','<f4','<f4','u1'),strict=False)))
            rows[row['key']].update(faces=len(new[0]),counts=counts)
            holder = ET.Element('folder')
            put_bytes(holder,row['key'],binary)
            a,b = packed_group(mmap,'Geometry',row['key'])
            edits.append((a,b,ET.tostring(holder[0],encoding='utf-8')))
            affected.append({'key':row['key'],'edited_source_faces':n_faces})
        if not affected:
            raise ValueError('No terrain changes')
        payload['triangles'] = sum(r['faces'] for r in payload['meshes'])
        edits.append((lo,hi,serialized(payload)))
        write_with_edits(mmap,DEST,edits)
    updated = load_place(DEST)
    assert packed[0].keys() == updated[0].keys()
    assert {k:v for k,v in packed[0].items() if k not in ('triangles','meshes')} == {k:v for k,v in updated[0].items() if k not in ('triangles','meshes')}
    old_rows = {r['key']:r for r in packed[0]['meshes']}
    new_rows = {r['key']:r for r in updated[0]['meshes']}
    changed = {r['key'] for r in affected}
    assert old_rows.keys() == new_rows.keys() == packed[2].keys() == updated[2].keys()
    assert changed == {k for k in old_rows if old_rows[k]!=new_rows[k] or packed[2][k]!=updated[2][k]}
    assert packed[1] == updated[1] and packed[3:] == updated[3:]
    update = native_arrays(updated)
    audit_after, _ = measures(update,audit_points,old_pts,new_pts)
    last, _ = measures(update,lanes,old_pts,new_pts)
    old_control = mesh_heights(old['ground'], outside)
    new_control = mesh_heights(update['ground'], outside)
    assert np.array_equal(np.isfinite(old_control),np.isfinite(new_control))
    displacement = np.nanmax(abs(old_control-new_control))
    print('audit buried before/after',audit_before['earth_above_treads_over_2cm'],audit_after['earth_above_treads_over_2cm'],flush=True)
    print(first,last,displacement,flush=True)
    if (last['earth_above_treads_over_2cm'] > first['earth_above_treads_over_2cm']*.35
        or last['height_observations']['older']['mean_absolute_error_m'] >= first['height_observations']['older']['mean_absolute_error_m']
        or last['height_observations']['newer']['mean_absolute_error_m'] >= first['height_observations']['newer']['mean_absolute_error_m']
        or displacement > 1e-5):
        raise ValueError('Native Memorial Glade stair comparison did not pass')
    write_json(ROOT/'receipt.json', {
        'status':'native_mesh_verified', 'baseline_sha256':expected,
        'way':WAY, 'tile':TILE,
        'centerline_audit_before':audit_before['earth_above_treads_over_2cm'],
        'centerline_audit_after':audit_after['earth_above_treads_over_2cm'],
        'centerline_audit_positions':len(audit_points),
        'nearby_route_centerline_controls':len(adjacent),
        'adjacent_footprint_overlap':intersecting_routes,
        'exact_unchanged_mesh_chunks':len(old_rows)-len(changed),
        'packed_placements_images_runtime_unchanged':True,
        'sources': {
          'osm':'https://www.openstreetmap.org/way/184900408',
          '2021':'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json',
          '2018':'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json'
        }, 'before':first, 'after':last, 'changed_meshes':affected,
        'sidewalk_and_terrain_control_probes':len(outside), 'max_outside_displacement_m':float(displacement),
        'step_counts_inferred':count, 'existing_treads_unchanged':True,
        'merge_spec': {'baseline':str(source.resolve()),'patch':str(DEST),'key':'177-memorial-glade-stair-terrain-clearance',
                       'patch_sha256':checksum(DEST),'nodes':'^r01_c04_ground$'},
    })


if __name__ == '__main__':
    replay(once(BASE))
