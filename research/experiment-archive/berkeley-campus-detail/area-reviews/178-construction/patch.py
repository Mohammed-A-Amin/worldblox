"""Clear survey-supported treads within the two existing stair corridors."""
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import box

from audit_native_routes import furniture_free_geometry, tile_surfaces, sample_routes
from benchmark_native import geometry_columns, load_place, once, read
from merge_checked_native import field, open_mapping, packed_group, serialized, write_with_edits
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]/'ground-photo-campus-v19-verified'
SOURCE = once(BASE)
DEST = OUT/'Berkeley - North Campus Central Stairs.rbxlx'
TILE = 'r01_c05'
EDITED = ('w24054423','w262173804')
HELD = 'w262146498'
BASE_HASH = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
assert checksum(SOURCE) == BASE_HASH

spec = importlib.util.spec_from_file_location('north_replay', OUT.parent/'north-stairs-v18/replay.py')
sculptor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sculptor)

manifest = read(BASE/'Rebuilt/geometry/manifest.json')
origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
grid = Grid(manifest['bounds_wsen'])
tiles = list(grid.tiles())
owner = next(i for i,t in enumerate(tiles) if t.key==TILE)
index = shapely.STRtree([t.polygon for t in tiles])
buildings, scenery, frozen = load_map(grid,Path('.cache/osm'),building_passages=True)
assert frozen['responses_sha256']==read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
features = {f.id:f for f in scenery.features if f.kind=='steps' and f.id in (*EDITED,HELD)}
payload, placements, blobs, images, runtime = load_place(SOURCE)
scale = payload['metersPerStud']

def get_layers(data, binary):
    local = furniture_free_geometry(data,binary,origin,index)[owner]
    return local, {k:tile_surfaces(v,binary,origin,scale) for k,v in local.items()}

layer, before = get_layers(payload,blobs)
surveys = {way:{year:np.load(OUT/f'{way}-{year}.npy') for year in (2021,2018)} for way in features}
routes, xy = sample_routes(scenery)
route_samples = {}
position = 0
for way,count in routes:
    q = xy[position:position+count]
    position += count
    if way.id in features and way.kind=='steps':
        route_samples[way.id] = q

outlines = []
sculpt_inputs = []
for way in EDITED:
    f = features[way]
    start,end = np.asarray(f.centerline.coords)[[0,-1]]
    axis = (end-start)/np.linalg.norm(end-start)
    axes = np.array([axis,axis[::-1]*[-1,1]])
    length = f.centerline.length
    width = f.geometry.area / length
    assert np.max(abs((np.asarray(f.centerline.coords)-start)@axes[1])) < .015
    count = _stair_count(f)
    mids = (np.arange(count)+.5)*length/count
    profile = mesh_heights(before['route'],start+np.c_[mids,np.zeros(count)]@axes)
    assert np.isfinite(profile).all()
    # Keep landing connections and the outer part of the mapped stair footprint.
    low,high = .3,length-.3
    half_width = .45*width
    limits = np.r_[low,low+.12,mids[(mids>low+.12)&(mids<high-.12)],high-.12,high]
    sides = half_width*np.array([-1,-.84,0,.84,1])
    outline = box(low,-half_width,high,half_width)
    world_outline = shapely.Polygon(np.asarray(outline.exterior.coords)@axes+start)
    outlines.append(world_outline)
    evans = [poly for fid,poly,_ in buildings if fid=='r6411209']
    assert evans
    print(way,'Evans mapped footprint distances',[round(g.distance(world_outline),3) for g in evans],flush=True)
    assert all(g.disjoint(world_outline) for g in evans)
    assert tiles[owner].polygon.covers(world_outline)
    layout = shapely.STRtree([box(a,c,b,d) for a,b in zip(limits,limits[1:])
                              for c,d in zip(sides,sides[1:])])
    # The donor rises along the original tread stations. Taper the cut to zero at its perimeter.
    sculpt_inputs.append((start,axes,length,width,outline,layout,mids,profile,world_outline))

def local_sculpt(columns, data):
    start,axes,length,width,outline,layout,mids,profile,_ = data
    sculptor.START,sculptor.AXES,sculptor.LENGTH,sculptor.WIDTH,sculptor.OUTLINE = start,axes,length,width,outline
    # Rebase the prior helper so its feather goes to zero at this corridor perimeter.
    rebased = shapely.affinity.translate(outline,xoff=-.3)
    sculptor.START = start + .3*axes[0]
    sculptor.LENGTH = length-.6
    sculptor.WIDTH = .9*width
    sculptor.OUTLINE = rebased
    inner = shapely.STRtree([shapely.affinity.translate(cell,xoff=-.3) for cell in layout.geometries])
    return sculptor.sculpt(columns,inner,(mids-.3,profile))

changed = {}
with open_mapping(SOURCE) as mapping:
    lo,hi,data = field(mapping,'manifest')
    rows = {r['key']:r for r in data['meshes']}
    edits = []
    for row in layer['ground']:
        if row['node'] != TILE+'_ground':
            continue
        key = row['key']
        columns = geometry_columns(row,blobs[key])
        columns[0] = (columns[0].astype(float)+row['center'])*scale+origin
        count = 0
        for donor in sculpt_inputs:
            result = local_sculpt(columns,donor)
            if result:
                columns,n = result
                count += n
        if not count:
            continue
        columns[0] = (columns[0]-origin)/scale-row['center']
        pack,counts = pack_corners(list(zip(columns,('<f4','<f4','<f4','u1'),strict=False)))
        rows[key].update(faces=len(columns[0]),counts=counts)
        holder = ET.Element('folder')
        put_bytes(holder,key,pack)
        a,b = packed_group(mapping,'Geometry',key)
        edits.append((a,b,ET.tostring(holder[0],encoding='utf-8')))
        changed[key] = {'edited_source_faces':count,'faces_before':row['faces'],'faces_after':len(columns[0])}
    assert changed
    data['triangles'] = sum(r['faces'] for r in data['meshes'])
    write_with_edits(mapping,DEST,[*edits,(lo,hi,serialized(data))])

after_data, after_placements, after_blobs, after_images, after_runtime = load_place(DEST)
assert blobs.keys()==after_blobs.keys()
assert {k for k in blobs if blobs[k]!=after_blobs[k]}==changed.keys()
assert placements==after_placements and images==after_images and runtime==after_runtime
assert all(a==b or a['key'] in changed for a,b in zip(payload['meshes'],after_data['meshes'],strict=True))
_, after = get_layers(after_data,after_blobs)

def measures(layers,way):
    q = route_samples[way]
    ground,route = [mesh_heights(layers[k],q) for k in ('ground','route')]
    result = {'centerline_positions':len(q),'buried_over_2cm':int((ground-route>.02).sum()),
              'terrain_minus_route_m':(ground-route).tolist(),'survey':{}}
    for year,pts in surveys[way].items():
        g,r = [mesh_heights(layers[k],pts[:,:2]) for k in ('ground','route')]
        visible = np.fmax(g,r)
        result['survey'][year] = {'returns':len(pts),'matched':int(np.isfinite(visible).sum()),
                                  'visible_mae_m':float(np.nanmean(abs(visible-pts[:,2]))),
                                  'route_mae_m':float(np.nanmean(abs(r-pts[:,2])))}
    return result

results = {way:{'before':measures(before,way),'after':measures(after,way),
                'existing_inferred_step_count':_stair_count(features[way])} for way in features}
print(results,flush=True)
other_stations = []
position = 0
for way,count in routes:
    q = xy[position:position+count]
    position += count
    if way.id not in EDITED or way.kind != 'steps':
        other_stations.extend(q[shapely.contains_xy(tiles[owner].polygon,*q.T)])
other_stations = np.asarray(other_stations)
adjacent_ground = [mesh_heights(layers['ground'],other_stations) for layers in (before,after)]
print('other route station terrain max',float(np.nanmax(abs(adjacent_ground[0]-adjacent_ground[1]))),flush=True)
assert np.allclose(*adjacent_ground,atol=1e-5,rtol=0,equal_nan=True)
controls = []
for x in np.arange(725,785,.4):
    for z in np.arange(150,200,.4):
        if not any(poly.buffer(.02).covers(shapely.Point(x,z)) for poly in outlines):
            controls.append((x,z))
other = xy[shapely.contains_xy(tiles[owner].polygon,*xy.T)]
other = other[~shapely.intersects_xy(shapely.union_all(outlines),*other.T)]
controls = np.r_[controls,other]
old_z,new_z = [mesh_heights(layers['ground'],controls) for layers in (before,after)]
assert np.array_equal(np.isfinite(old_z),np.isfinite(new_z))
outside = float(np.nanmax(abs(old_z-new_z)))
print('outside',outside,'controls',len(controls),flush=True)
assert outside < 1e-5
assert results[HELD]['before']==results[HELD]['after']
for way in EDITED:
    first,last = results[way]['before'],results[way]['after']
    assert last['buried_over_2cm'] < first['buried_over_2cm']
    assert all(last['survey'][y]['visible_mae_m'] < first['survey'][y]['visible_mae_m'] for y in (2018,2021))
write_json(OUT/'receipt.json',{
    'status':'verified_partial_patch','tile':TILE,'baseline_sha256':BASE_HASH,'ways':results,
    'changed_meshes':changed,'unchanged_mesh_blobs':len(blobs)-len(changed),
    'outside_ground_controls':len(controls),'adjacent_route_centerline_controls':len(other_stations),
    'max_outside_ground_displacement_m':outside,'route_paving_placements_images_runtime_byte_equal':True,
    'held':{HELD:'The first two station bins have no classified-ground returns in either survey. The 2018 corridor has 10 returns and lowering to the existing concrete is not independently supported at all flagged stations.'},
    'limitations':'Packed geometric readback only. Class-2 returns do not establish field tread counts or individual riser details. No Studio runtime check.',
    'sources':{
        '2018':'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json',
        '2021':'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json',
        'OSM':[f'https://www.openstreetmap.org/way/{way[1:]}' for way in features],
        'audit':str(BASE/'V19 Route centerline audit.json'),
        'world_frame':str(BASE/'Rebuilt/geometry/manifest.json')},
    'merge_spec':{'key':'north-campus-central-stairs-clearance','baseline':str(SOURCE),'patch':str(DEST),
                  'patch_sha256':checksum(DEST),'nodes':'^r01_c05_ground$'}
})
