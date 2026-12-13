"""Replay narrow terrain clearance on independently supported Bowles stair spans."""
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import box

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

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'ground-photo-campus-v19-verified'
SOURCE = once(BASE)
DEST = ROOT / 'Berkeley - Bowles Stair Clearance.rbxlx'
HASH = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
TILE = 'r01_c08'
SPANS = {'w1033362960': (7.5, 12.15), 'w38939370': (5.55, 11.4)}
FLIGHTS = {2021:'CA_AlamedaCo_3_2021', 2018:'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'}

spec = importlib.util.spec_from_file_location('clearance', ROOT.parent/'north-stairs-v18/replay.py')
clearance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clearance)

assert checksum(SOURCE) == HASH
manifest = read(BASE/'Rebuilt/geometry/manifest.json')
origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
grid = Grid(manifest['bounds_wsen'])
tiles = list(grid.tiles())
owner = next(i for i,t in enumerate(tiles) if t.key == TILE)
index = shapely.STRtree([t.polygon for t in tiles])
_, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
assert frozen['responses_sha256'] == read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
original = load_place(SOURCE)
scale = original[0]['metersPerStud']


def local_parts(packed):
    payload, _, blobs, _, _ = packed
    catalog = furniture_free_geometry(payload, blobs, origin, index)[owner]
    return catalog, {k:tile_surfaces(rows,blobs,origin,scale) for k,rows in catalog.items()}


catalog, before = local_parts(original)
work = []
for way, (lo,hi) in SPANS.items():
    feature = next(f for f in scenery.features if f.id == way and f.kind == 'steps')
    line = feature.centerline
    start,end = [np.array(line.interpolate(s).coords[0]) for s in (lo,hi)]
    axis = (end-start)/(hi-lo)
    assert np.isclose(np.linalg.norm(axis),1)
    axes = np.array([axis,axis[::-1]*[-1,1]])
    width = .85*feature.geometry.area/line.length
    outline = shapely.Polygon(np.asarray(box(0,-width/2,hi-lo,width/2).exterior.coords)@axes+start)
    assert tiles[owner].polygon.covers(outline)
    neighbors = [scenery.features[i] for i in scenery.index.query(outline,predicate='intersects')]
    overlaps = [(f.id,round(outline.intersection(f.geometry).area,4)) for f in neighbors
                if f.id != way and f.kind in ('road','area','bridge','steps')]
    for neighbor in neighbors:
        if any(w == neighbor.id and area > 0 for w,area in overlaps):
            coords = shapely.get_coordinates(outline.intersection(neighbor.geometry))
            print(neighbor.id, lo + (coords-start) @ axis, flush=True)
    print(way,'other route overlaps',overlaps,flush=True)
    assert not any(area > .0001 for _,area in overlaps), overlaps
    work.append((feature, start, axes, width, hi-lo, outline))


def modified_columns(row):
    cols = geometry_columns(row,original[2][row['key']])
    cols[0] = (cols[0].astype(float)+row['center'])*scale+origin
    changed = []
    for feature,start,axes,width,length,_ in work:
        clearance.START,clearance.AXES,clearance.WIDTH,clearance.LENGTH = start,axes,width,length
        clearance.OUTLINE = box(0,-width/2,length,width/2)
        along = np.unique(np.r_[0.,.12,np.arange(.18,length-.12,.12),length-.12,length])
        lateral = width*np.array([-.5,-.4,0,.4,.5])
        layout = shapely.STRtree([box(a,c,b,d) for a,b in zip(along,along[1:])
                                  for c,d in zip(lateral,lateral[1:])])
        station_xy = np.c_[along,np.zeros(len(along))]@axes+start
        donor = mesh_heights(before['route'],station_xy)
        assert np.isfinite(donor).all()
        # The helper subtracts 0.155 m. Here the intended center clearance is 0.045 m.
        result = clearance.sculpt(cols,layout,(along,donor+.110))
        if result is not None:
            cols,faces = result
            changed.append((feature.id,faces))
    if changed:
        cols[0] = (cols[0]-origin)/scale-row['center']
        return cols,changed


def metrics(parts,xy,observed=None):
    ground,route = (mesh_heights(parts[k],xy) for k in ('ground','route'))
    walking = np.fmax(ground,route)
    out = {'probes':len(xy),'route_hits':int(np.isfinite(route).sum()),
           'terrain_hits':int(np.isfinite(ground).sum()),'buried_over_2cm':int((ground>route+.02).sum())}
    if observed is not None:
        out['walking_mae_m'] = float(np.mean(abs(walking-observed)))
        out['route_mae_m'] = float(np.mean(abs(route-observed)))
        out['terrain_mae_m'] = float(np.mean(abs(ground-observed)))
    return out


edits, changed_rows = [], {}
with open_mapping(SOURCE) as raw:
    lo,hi,payload = field(raw,'manifest')
    rows = {r['key']:r for r in payload['meshes']}
    for old_row in catalog['ground']:
        if old_row['node'] != TILE+'_ground':
            continue
        row = rows[old_row['key']]
        result = modified_columns(row)
        if result is None:
            continue
        cols, changes = result
        blob,counts = pack_corners(list(zip(cols,('<f4','<f4','<f4','u1'),strict=False)))
        row.update(faces=len(cols[0]),counts=counts)
        holder = ET.Element('folder')
        put_bytes(holder,row['key'],blob)
        a,b = packed_group(raw,'Geometry',row['key'])
        edits.append((a,b,ET.tostring(holder[0],encoding='utf-8')))
        changed_rows[row['key']] = {'before_faces':old_row['faces'],'after_faces':row['faces'],
                                    'source_faces_cut_by_way':dict(changes)}
    assert changed_rows
    payload['triangles'] = sum(r['faces'] for r in payload['meshes'])
    edits.append((lo,hi,serialized(payload)))
    write_with_edits(raw,DEST,edits)

candidate = load_place(DEST)
assert original[1] == candidate[1] and original[3:] == candidate[3:]
assert original[2].keys() == candidate[2].keys()
assert {k for k in original[2] if original[2][k] != candidate[2][k]} == set(changed_rows)
assert [r for r in original[0]['meshes'] if r['key'] not in changed_rows] == [
    r for r in candidate[0]['meshes'] if r['key'] not in changed_rows]
_,after = local_parts(candidate)
results = {}
for f,start,axes,width,length,outline in work:
    phases = {'before':before,'after':after}
    stations = shapely.get_coordinates(shapely.line_interpolate_point(f.centerline,np.arange(1,f.centerline.length,2)))
    lanes = np.array([(s,x) for s in np.linspace(.15,length-.15,121)
                      for x in np.array([-.3,0,.3])*width])@axes+start
    controls = np.array([(s,x) for s in np.linspace(-.75,length+.75,121)
                         for x in np.array([-.65,-.51,.51,.65])*width])@axes+start
    controls = np.vstack([controls,np.array([(-.08,0),(length+.08,0)])@axes+start])
    displacement = abs(mesh_heights(before['ground'],controls)-mesh_heights(after['ground'],controls))
    assert np.isfinite(displacement).all() and displacement.max()<1e-5
    report = {'span_along_osm_m':SPANS[f.id],'cut_width_m':width,'inferred_steps_preserved':_stair_count(f),
              'outside_ground_controls':len(controls),'max_outside_ground_delta_m':float(displacement.max()),
              'original_audit_stations':{k:metrics(v,stations) for k,v in phases.items()},
              'localized_lanes':{k:metrics(v,lanes) for k,v in phases.items()},'survey':{}}
    assert report['localized_lanes']['after']['buried_over_2cm'] < report['localized_lanes']['before']['buried_over_2cm']
    for year in FLIGHTS:
        arr = np.load(ROOT/f'{f.id}-{year}.npy')
        mask = shapely.contains_xy(outline,arr[:,1],arr[:,2])
        assert mask.sum()>=5
        report['survey'][year] = {region:{k:metrics(v,points[:,1:3],points[:,3]) for k,v in phases.items()}
                                  for region,points in [('full_way',arr),('edit_footprint',arr[mask])]}
        for region in ('full_way','edit_footprint'):
            grades = report['survey'][year][region]
            assert grades['after']['walking_mae_m'] < grades['before']['walking_mae_m']
    results[f.id] = report
    print(f.id,report,flush=True)

write_json(ROOT/'receipt.json',{
    'status':'verified_candidate','owner_tile':TILE,'baseline_sha256':HASH,'changed_meshes':changed_rows,
    'packed_readback':{'unchanged':'all other packed geometry, mesh records, placements, images and runtime sections',
                       'studio_runtime_tested':False},
    'ways':results,
    'evidence_links':{
        **{way:f'https://www.openstreetmap.org/way/{way[1:]}' for way in SPANS},
        **{str(year):f'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{flight}/ept.json'
           for year,flight in FLIGHTS.items()}},
    'limitations':['Only independently supported interior spans were edited. Endpoint tie-ins and remaining burial were held.',
                   'The lidar comparison uses non-withheld class-2 points. It does not resolve exact riser counts or validate avatar traversal.'],
    'merge_spec':{'key':'bowles-hillside-stair-clearance-r01-c08','baseline':str(SOURCE),'patch':str(DEST),
                  'patch_sha256':checksum(DEST),'nodes':'^r01_c08_ground$'},
})
