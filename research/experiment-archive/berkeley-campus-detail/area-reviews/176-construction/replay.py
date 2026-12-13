"""Clear measured terrain interference within the existing w221882733 stairs."""
import importlib.util
import json
import xml.etree.ElementTree as ET

import numpy as np
import shapely

from probe import BASE, BASE_HASH, FLIGHTS, ROOT, stats
from audit_native_routes import furniture_free_geometry, sample_routes, tile_surfaces
from benchmark_native import geometry_columns, load_place, once, read
from merge_checked_native import field, open_mapping, packed_group, serialized, write_with_edits
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners
from pathlib import Path

CUTS = {'w221882733': [(2.1, 11.9), (14.6, 18.2)], 'w1013176591': [(.62, 8.3)]}
OWNER = 'r04_c09'
NODE = OWNER + '_ground'
TARGET = ROOT / 'Berkeley Campus - Piedmont Southeast Stairs.rbxlx'

helper_path = ROOT.parent/'north-stairs-v18/replay.py'
spec = importlib.util.spec_from_file_location('north_stair_sculpt', helper_path)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)

source = once(BASE)
assert checksum(source) == BASE_HASH
manifest = read(BASE/'Rebuilt/geometry/manifest.json')
origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
grid = Grid(manifest['bounds_wsen'])
tiles = list(grid.tiles())
tile_idx = next(i for i, t in enumerate(tiles) if t.key == OWNER)
tile = tiles[tile_idx]
index = shapely.STRtree([t.polygon for t in tiles])
_, scenery, cache = load_map(grid, Path('.cache/osm'), building_passages=True)
assert cache['responses_sha256'] == read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
route_rows, route_xy = sample_routes(scenery)
route_ids = np.repeat([f.id for f, _ in route_rows], [n for _, n in route_rows])
baseline = load_place(source)
scale = baseline[0]['metersPerStud']
catalog = furniture_free_geometry(baseline[0], baseline[2], origin, index)[tile_idx]
paving = tile_surfaces(catalog['route'], baseline[2], origin, scale)
old_ground = tile_surfaces(catalog['ground'], baseline[2], origin, scale)
cuts = []
for way, intervals in CUTS.items():
    feature = next(f for f, _ in route_rows if f.id == way)
    begin, end = np.asarray(feature.centerline.coords)[[0, -1]]
    axis = (end - begin)/np.linalg.norm(end - begin)
    axes = np.array([axis, axis[::-1]*[-1, 1]])
    for first, last in intervals:
        start, length, width = begin + first*axis, last-first, 1.30
        outline = shapely.box(0, -width/2, length, width/2)
        outline_world = shapely.transform(outline, lambda a: a @ axes + start)
        assert feature.geometry.covers(outline_world) and tile.polygon.covers(outline_world), way
        overlaps = [f.id for f in scenery.features if f.id != way and f.kind in ('road','steps','bridge')
                    and f.geometry.intersection(outline_world).area > .005]
        assert not overlaps, (way, overlaps)
        limits = np.r_[0, .18, np.arange(.36, length-.19, .18), length-.18, length]
        edges = width*np.array([-.5, -.32, 0, .32, .5])
        layout = shapely.STRtree([shapely.box(a,c,b,d) for a,b in zip(limits,limits[1:])
                                 for c,d in zip(edges,edges[1:])])
        sample_x = np.linspace(0, length, int(length/.045)+1)
        levels = mesh_heights(paving, np.c_[sample_x, np.zeros(len(sample_x))]@axes+start)
        assert np.isfinite(levels).all(), way
        cuts.append((start, axes, outline, length, width, outline_world, layout, (sample_x, levels)))
print('Three owner-tile cut windows exclude adjacent route footprints.', flush=True)

edits, changed = [], {}
with open_mapping(source) as mmap:
    lo, hi, payload = field(mmap, 'manifest')
    for row in payload['meshes']:
        if row['node'] != NODE:
            continue
        blob = baseline[2][row['key']]
        cols = geometry_columns(row, blob)
        cols[0] = (cols[0].astype(float)+row['center'])*scale+origin
        after, source_faces = cols, 0
        for start, axes, outline, length, width, _, layout, donor in cuts:
            helper.START, helper.AXES, helper.OUTLINE = start, axes, outline
            helper.LENGTH, helper.WIDTH, helper.CENTER_FRACTION = length, width, .32
            modified = helper.sculpt(after,layout,donor)
            if modified is not None:
                after, count = modified
                source_faces += count
        if not source_faces:
            continue
        after[0] = (after[0]-origin)/scale-row['center']
        binary, counts = pack_corners(list(zip(after, ('<f4','<f4','<f4','u1'))))
        changed[row['key']] = {'source_faces_split': source_faces, 'faces_before': row['faces'],
                               'faces_after': len(after[0])}
        row.update(faces=len(after[0]),counts=counts)
        holder = ET.Element('folder')
        put_bytes(holder,row['key'],binary)
        a,b = packed_group(mmap,'Geometry',row['key'])
        edits.append((a,b,ET.tostring(holder[0],encoding='utf-8')))
    assert changed
    payload['triangles'] = sum(r['faces'] for r in payload['meshes'])
    edits.append((lo,hi,serialized(payload)))
    write_with_edits(mmap,TARGET,edits)

reloaded = load_place(TARGET)
assert baseline[1] == reloaded[1] and baseline[3:] == reloaded[3:]
assert baseline[2].keys() == reloaded[2].keys()
assert {k for k in baseline[2] if baseline[2][k]!=reloaded[2][k]} == set(changed)
for left, right in zip(baseline[0]['meshes'], reloaded[0]['meshes'], strict=True):
    if left['key'] not in changed:
        assert left == right
updated = {r['key']:r for r in reloaded[0]['meshes']}
new_ground = tile_surfaces([updated[r['key']] for r in catalog['ground']], reloaded[2], origin, scale)

def compare(xy):
    route = mesh_heights(paving,xy)
    before = mesh_heights(old_ground,xy)
    after = mesh_heights(new_ground,xy)
    return route, before, after

checks = {}
for way in CUTS:
    stations = route_xy[route_ids == way]
    route, before, after = compare(stations)
    expected = {'w221882733':4, 'w1013176591':3}[way]
    buried_before = int(np.count_nonzero(before > route+.02))
    buried_after = int(np.count_nonzero(after > route+.02))
    assert buried_before == expected and buried_after < expected, (way, buried_before, buried_after)
    check = {'before': {'buried_centerline':buried_before}, 'after': {'buried_centerline':buried_after},
             'centerline_probes':len(stations)}
    for year in FLIGHTS:
        points = np.load(ROOT/f'{way}-{year}.npy')
        route, before, after = compare(points[:,:2])
        for label, ground in [('before', before),('after',after)]:
            check[label][year] = stats(np.fmax(route,ground),points[:,2])
        assert check['after'][year]['mae_m'] < check['before'][year]['mae_m'], (way,year,check)
    checks[way] = check
outside = []
outline_union = shapely.union_all([cut[5] for cut in cuts])
for start, axes, outline, length, width, *_ in cuts:
    xy = np.array([(x,y) for x in np.linspace(-1,length+1,220) for y in np.linspace(-2,2,29)])
    xy = xy@axes+start
    outside.extend(xy[~shapely.contains_xy(outline_union,*xy.T)])
off_xy = np.asarray(outside)
adjacent = route_xy[~np.isin(route_ids,list(CUTS)) & shapely.contains_xy(tile.polygon,*route_xy.T)]
control_xy = np.vstack((off_xy,adjacent))
_, before, after = compare(control_xy)
assert np.array_equal(np.isfinite(before),np.isfinite(after))
max_delta = float(np.nanmax(np.abs(after-before)))
assert max_delta < .00001
print(checks, changed, max_delta, flush=True)
evidence = read(ROOT/'observations.json')
receipt = {
    'status':'native_mesh_verified_with_candidate_holds',
    'owner_tile':OWNER, 'baseline_sha256':BASE_HASH, 'changed_node':NODE,
    'changed_chunks':changed, 'edited_ways':list(CUTS), 'existing_inferred_step_counts':{w:evidence[w]['step_count'] for w in CUTS},
    'edited_outlines_east_south_m':[list(cut[5].exterior.coords) for cut in cuts],
    'comparisons':checks, 'outside_terrain_probes':len(off_xy), 'adjacent_route_centerline_probes':len(adjacent),
    'max_off_edit_level_change_m':max_delta,
    'packed_readback':{'other_geometry_chunks_byte_equal': len(baseline[2])-len(changed),
                       'placements_images_and_runtime_equal':True},
    'holds':{
        'w1013176552': 'The 2021 flight has no returns within 0.75 m along station of any of the five buried audit positions. The 2018 heights are several metres higher than the native path there, so the two flights do not establish a common stair surface.'
    },
    'sources':{
        '2021':'https://www.fisheries.noaa.gov/inport/item/71712',
        '2018':'https://www.fisheries.noaa.gov/inport/item/58957',
        'osm':[f'https://www.openstreetmap.org/way/{w[1:]}' for w in evidence],
        'route_audit':str(BASE/'V19 Route centerline audit.json'),
        'observations':str(ROOT/'observations.json')
    },
    'limitations':'Survey returns resolve the walking grade and terrain overlap; the individual tread count is modeled. Verification decodes the packed place offline.',
    'merge_spec':{'key':'176-piedmont-southeast-stairs','baseline':str(source),
                  'patch':str(TARGET),'patch_sha256':checksum(TARGET),'nodes':f'^{NODE}$'}
}
write_json(ROOT/'receipt.json',receipt)
