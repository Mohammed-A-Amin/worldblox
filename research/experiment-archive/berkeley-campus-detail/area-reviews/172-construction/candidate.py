"""Test a local survey-supported cut around station 17, then pack only a passing candidate."""
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.ops import substring
import trimesh

from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import geometry_columns, load_place, once, read
from merge_checked_native import additions, field, open_mapping, packed_group, serialized, write_with_edits
from probe import BASE, FLIGHTS, ROOT
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

WAY = 'w1013182140'
NODE = 'r01_c07_ground'


def surface_from_corners(corners):
    vertices = corners.reshape(-1, 3)
    return trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)


def cut_ground(columns, transforms, extent, layout, route):
    start, axes, width = transforms
    positions = columns[0]
    local = (positions[:, :, [0, 2]] - start) @ axes.T
    bounds = np.asarray(extent.bounds).reshape(2, 2)
    inside = np.all(local.min(axis=1) <= bounds[1], axis=1)
    inside &= np.all(local.max(axis=1) >= bounds[0], axis=1)
    inside &= np.cross(positions[:, 1]-positions[:, 0], positions[:, 2]-positions[:, 0])[:, 1] > 1e-8
    pieces = []
    keep = np.ones(len(positions), dtype=bool)
    for index in np.flatnonzero(inside):
        triangle = shapely.Polygon(local[index])
        if triangle.intersection(extent).area < 1e-10:
            continue
        regions = [triangle.difference(extent)]
        regions.extend(triangle.intersection(layout.geometries[i]) for i in layout.query(triangle))
        polygons = [p for p in shapely.get_parts(regions) if p.geom_type == 'Polygon' and p.area > 1e-10]
        faces = shapely.orient_polygons(
            shapely.get_parts(shapely.constrained_delaunay_triangles(polygons)), exterior_cw=True
        )
        points = np.array([np.asarray(face.exterior.coords)[:3] for face in faces])
        delta = local[index][1:] - local[index][0]
        weights = (points - local[index][0]) @ np.linalg.inv(delta)
        weights = np.concatenate([1-weights.sum(axis=-1, keepdims=True), weights], axis=-1)
        xyz, normals, uv, *paint = [weights @ col[index] for col in columns]
        station, lateral = points.transpose(2, 0, 1)
        feather = np.minimum((1.0-abs(station))/.65, (width*.49-abs(lateral))/(width*.2))
        query = points.reshape(-1, 2) @ axes + start
        # Keep the continuous terrain below both sides of a nearby discrete riser.
        samples = [mesh_heights(route, query + offset * axes[0]) for offset in (-.09, 0, .09)]
        route_y = np.fmin(np.fmin(samples[0], samples[1]), samples[2]).reshape(station.shape)
        lowering = np.maximum(0, xyz[:, :, 1] - route_y + .04)
        lowering = np.where(np.isfinite(lowering), lowering, 0) * np.clip(feather, 0, 1)
        if lowering.max() < 1e-6:
            continue
        xyz[:, :, 1] -= lowering
        normal = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        pieces.append((xyz, np.repeat(normal[:, None], 3, axis=1), uv, *[np.round(c) for c in paint]))
        keep[index] = False
    return [np.concatenate([col[keep], *[p[i] for p in pieces]]) for i, col in enumerate(columns)]


def main():
    evidence = read(ROOT/'evidence.json')
    source = once(BASE)
    manifest = read(BASE/'Rebuilt/geometry/manifest.json')
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    _, map_data, _ = load_map(grid, ROOT.parents[3]/'.cache'/'osm', building_passages=True)
    features = [f for f in map_data.features if f.kind in {'steps', 'road', 'bridge'}]
    stair = next(f for f in features if f.id == WAY and f.kind == 'steps')
    tiles = list(grid.tiles())
    owner = next(i for i, tile in enumerate(tiles) if tile.key == 'r01_c07')
    line = stair.centerline
    short = substring(line, 16, 18)
    assert len(short.coords) == 2, short.wkt
    a, b = np.asarray(short.coords)
    start = (a+b)/2
    axis = (b-a)/2
    axes = np.array([axis, axis[::-1]*[-1, 1]])
    width = evidence['ways'][WAY]['width_m']
    lateral = width * np.array([-.49, -.29, 0, .29, .49])
    stations = np.linspace(-1, 1, 25)
    extent = shapely.box(-1, lateral[0], 1, lateral[-1])
    outline = shapely.Polygon(np.asarray(extent.exterior.coords) @ axes + start)
    assert tiles[owner].polygon.contains(outline), 'The proposed corridor intersects another tile.'
    assert stair.geometry.buffer(1e-6).covers(outline), 'The proposed corridor extends past the assigned stair.'
    overlaps = {f.id: f.geometry.intersection(outline).area for f in features
                if f.id != WAY and f.geometry.intersects(outline)}
    write_json(ROOT/'candidate-footprint.json', {'way':WAY, 'outline':shapely.to_geojson(outline),
                                                 'overlap_area_m2':overlaps})
    if any(area > .0001 for area in overlaps.values()):
        raise ValueError(f'The proposed cut intersects neighboring routes: {overlaps}')
    boundaries = shapely.STRtree([shapely.box(x0,y0,x1,y1)
        for x0,x1 in zip(stations[:-1],stations[1:]) for y0,y1 in zip(lateral[:-1],lateral[1:])])
    payload, placements, blobs, images, runtime = load_place(source)
    scale = payload['metersPerStud']
    catalog = furniture_free_geometry(payload, blobs, origin, shapely.STRtree([t.polygon for t in tiles]))[owner]
    route = tile_surfaces(catalog['route'], blobs, origin, scale)
    route_faces = route.vertices[route.faces]
    xy = route_faces[:, :, [0, 2]]
    lo, hi = np.asarray(outline.bounds).reshape(2, 2)
    route = surface_from_corners(route_faces[
        np.all(xy.max(axis=1) >= lo-.2, axis=1) & np.all(xy.min(axis=1) <= hi+.2, axis=1)
    ])
    rows = [row for row in catalog['ground'] if row['node'] == NODE]
    assert rows
    old_ground = tile_surfaces(catalog['ground'], blobs, origin, scale)
    edited, parts = {}, []
    for row in catalog['ground']:
        columns = geometry_columns(row, blobs[row['key']])
        columns[0] = (columns[0].astype(float)+row['center'])*scale+origin
        if row['node'] == NODE:
            changed = cut_ground(columns, (start,axes,width), extent, boundaries, route)
            if len(changed[0]) > len(columns[0]):
                parts.append(surface_from_corners(changed[0]))
                changed[0] = (changed[0]-origin)/scale-row['center']
                binary, counts = pack_corners(list(zip(changed, ('<f4','<f4','<f4','u1'))))
                edited[row['key']] = (binary, counts, len(changed[0]))
                continue
        parts.append(surface_from_corners(columns[0]))
    assert edited
    lane = np.array([(x,y*width) for x in np.linspace(-.30,.30,31) for y in (-.2,0,.2)]) @ axes + start
    control = np.array([(x,y*width) for x in np.linspace(-2,2,61) for y in (-.60,.60)]) @ axes + start

    def measures(ground):
        center = start[None, :]
        center_ground = float(mesh_heights(ground, center)[0])
        center_route = float(mesh_heights(route, center)[0])
        output = {'buried_over_2cm': int((mesh_heights(ground,lane)-mesh_heights(route,lane)>.02).sum()),
                  'station_17_m': {'terrain_m':center_ground, 'route_m':center_route,
                                   'terrain_above_route_m':center_ground-center_route}}
        for year in FLIGHTS:
            pts = np.load(ROOT/f'{WAY}-{year}.npy')
            local = (pts[:,:2]-start) @ axes.T
            pts = pts[(abs(local[:,0])<=.5) & (abs(local[:,1])<=width*.35)]
            visible = np.fmax(mesh_heights(ground,pts[:,:2]),mesh_heights(route,pts[:,:2]))
            output[year] = {'returns':len(pts),'visible_mae_m':float(np.mean(abs(visible-pts[:,2])))}
        return output

    before = measures(old_ground)
    planned = measures(trimesh.util.concatenate(parts))
    print(before, planned, flush=True)
    assert before['buried_over_2cm'] > 0 and planned['buried_over_2cm'] == 0
    for year in FLIGHTS:
        assert planned[year]['returns'] >= 3 and planned[year]['visible_mae_m'] < before[year]['visible_mae_m']
    output = ROOT/'Berkeley Campus - Greek Theatre Hillside Clearance.rbxlx'
    with open_mapping(source) as mapping:
        low, high, native = field(mapping,'manifest')
        edits = []
        for row in native['meshes']:
            if row['key'] not in edited:
                continue
            binary, counts, faces = edited[row['key']]
            row.update(counts=counts, faces=faces)
            holder = ET.Element('holder')
            put_bytes(holder,row['key'],binary)
            a,b = packed_group(mapping,'Geometry',row['key'])
            edits.append((a,b,ET.tostring(holder[0],encoding='utf-8')))
        native['triangles'] = sum(row['faces'] for row in native['meshes'])
        write_with_edits(mapping, output, [*edits,(low,high,serialized(native))])
    new_payload, new_placements, new_blobs, new_images, new_runtime = load_place(output)
    assert new_payload == native
    assert new_blobs.keys() == blobs.keys()
    assert {k for k in blobs if new_blobs[k] != blobs[k]} == set(edited)
    assert new_placements == placements and new_images == images and new_runtime == runtime
    keys = {r['key'] for r in catalog['ground']}
    packed_ground = tile_surfaces([r for r in new_payload['meshes'] if r['key'] in keys], new_blobs, origin, scale)
    after = measures(packed_ground)
    error = np.nanmax(abs(mesh_heights(old_ground,control)-mesh_heights(packed_ground,control)))
    assert error < 1e-5
    assert after['buried_over_2cm'] == 0
    assert all(after[year]['visible_mae_m'] < before[year]['visible_mae_m'] for year in FLIGHTS)
    spec = {'key':'172-greek-hillside-clearance','baseline':str(source.resolve()),
            'patch':str(output),'patch_sha256':checksum(output),'nodes':r'^r01_c07_ground$'}
    assert checksum(source) == evidence['baseline_sha256']
    with open_mapping(source) as baseline, open_mapping(output) as patch:
        _, _, _, transfer = additions(field(baseline,'manifest')[2], payload, new_payload,
                                      baseline, baseline, patch, spec)
    assert {row['key'] for row in transfer} == set(edited)
    write_json(ROOT/'receipt.json', {
        'status':'native_mesh_verified', 'way':WAY,'tile':'r01_c07','baseline_sha256':evidence['baseline_sha256'],
        'before':before,'after':after,'validation_lane_probes':len(lane),'outside_control_probes':len(control),
        'outside_max_delta_m':error,'changed_geometry_keys':list(edited),'evidence':'evidence.json',
        'sources':{year:f'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{flight}/ept.json'
                   for year,flight in FLIGHTS.items()} | {'osm':'https://www.openstreetmap.org/way/1013182140'},
        'limitations':'Local station 17 m corridor only. Survey returns do not establish new landing outlines or step counts. Offline payload verification.',
        'merge_spec':spec,'merge_transfer':transfer,
        'baseline_audit_buried':{way: row['audit']['buried_over_2cm'] for way,row in evidence['ways'].items()},
        'owner_tile_observations':{way:{year:stats['returns'] for year,stats in row['surveys'].items()}
                                   for way,row in evidence['ways'].items()},
        'verification':{'native_offline_reopen':True,'native_merge_preflight':True,
                        'route_placement_image_and_runtime_payloads_identical':True,'studio_run':False}})


if __name__ == '__main__':
    main()
