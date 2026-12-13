"""Compare the live arborist inventory with the exact packed V7 canopy and survey crowns."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from scipy.spatial import cKDTree
import shapely
import trimesh

from audit_native_routes import furniture_free_geometry, tile_surfaces
from audit_native_walls import read_manifest
from benchmark_native import geometry_columns, load_place, once, read
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import Survey

here=Path(__file__).resolve().parents[1]
root=here.parents[1]
build=root/(sys.argv[1] if len(sys.argv)>1 else 'ground-photo-campus-v7-verified')
place=once(build)
manifest=read_manifest(build)
origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
grid=Grid(manifest['bounds_wsen'])
rows0=read(here/'layer31-tree-measurements.json'); records=[a['attributes'] for a in rows0]
old={a['attributes']['Tree_ID']:a for a in read(here/'layer12-tree-measurements.json')}
assert len(records)==len({a['OBJECTID'] for a in records})==4324
canonical={}
repeats=Counter(a['Tree_ID'] for a in records)
for a in records: canonical.setdefault(a['Tree_ID'], a)
rows=list(canonical.values())
unique_ids=np.array([repeats[a['Tree_ID']]==1 for a in rows])
assert len({(a['Tree_ID'],a['Longitude'],a['Latitude']) for a in records})==len(rows)
moved=[]; fields=Counter()
for row in rows:
    prior=old.get(row['Tree_ID'])
    if prior is None: continue
    attrs=prior['attributes']
    for name in ('Botanical','Common','Exact_Height','Exact_DBH','F__of_Trunks'):
        fields[name]+=int(row[name]!=attrs[name])
    xa,za=grid.project(prior['geometry']['x'],prior['geometry']['y']); xb,zb=grid.project(row['Longitude'],row['Latitude'])
    moved.append(float(np.hypot(xb-xa,zb-za)))
xy=np.array(grid.project([a['Longitude'] for a in rows],[a['Latitude'] for a in rows])).T
centers=shapely.points(xy)
region=shapely.covers(grid.polygon,centers)
heights=np.array([a['Exact_Height'] or 0 for a in rows])*.3048
dbh=np.array([a['Exact_DBH'] or 0 for a in rows])*.0254
count=np.array([a['F__of_Trunks'] or 0 for a in rows])
buildings,scenery,pinned=load_map(grid,Path('.cache/osm'),building_passages=True)
assert pinned['responses_sha256']==read(build/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
map_trees=[f for f in scenery.features if f.kind=='tree']
map_xy=np.asarray([f.geometry.coords[0] for f in map_trees]);osm_distance=cKDTree(map_xy).query(xy)[0]
crowns=read(build/'survey-canopy.json')['accepted']
points=np.asarray([r['east_south_m'] for r in crowns])
assign_ids=cKDTree(xy[region]).query(points,distance_upper_bound=6.0)
crown_distance=cKDTree(points).query(xy)[0]

meta,_,blobs,_,_=load_place(place)
foliage=[info for info in meta['meshes'] if not info.get('collisionProxy') and len(info['node'].split('_'))>2
         and (info['node'].split('_')[2]=='foliage' or info['node'].endswith('_crown'))]
bark=[info for info in meta['meshes'] if not info.get('collisionProxy') and len(info['node'].split('_'))>2
      and (info['node'].split('_')[2]=='bark' or info['node'].endswith('_trunk'))]

def packed(info):
    return (geometry_columns(info,blobs[info['key']])[0].astype(float)+info['center'])*meta['metersPerStud']+origin


def raw(points):
    verts=points.reshape(-1,3)
    return trimesh.Trimesh(verts,np.arange(len(verts)).reshape(-1,3),process=False)

stems=[]
for info in bark:
    mesh=raw(packed(info)); mesh.merge_vertices(digits_vertex=5)
    for component in mesh.split(only_watertight=False):
        low,high=component.bounds
        span=high-low
        if .3<span[1]<45 and max(span[0],span[2])<3.5 and len(component.faces)>=8:
            stems.append(((low+high)*.5)[[0,2]])
stems=np.asarray(stems)
assert len(stems)>=len(map_trees)
stems_d=cKDTree(stems).query(xy)[0]

top=np.full(len(rows),np.nan); ground=np.full(len(rows),np.nan)
tiles=list(grid.tiles())
index=shapely.STRtree([tile.polygon for tile in tiles])
by_index=furniture_free_geometry(meta,blobs,origin,index)
catalog={tile.key:by_index[i] for i,tile in enumerate(tiles)}
for tile in grid.tiles():
    pick=np.flatnonzero(region & shapely.intersects_xy(tile.polygon,*xy.T))
    if not len(pick): continue
    subset=[info for info in foliage if info['node'].startswith(tile.key+'_')]
    if subset:
        mesh=raw(np.concatenate([packed(info) for info in subset]))
        top[pick]=np.fmax(top[pick],mesh_heights(mesh,xy[pick]))
    group=catalog[tile.key]['ground']
    if group:
        ground[pick]=np.fmax(ground[pick],mesh_heights(tile_surfaces(group,blobs,origin,meta['metersPerStud']),xy[pick]))

cache=Path('.cache/worldblox/survey/derived/24e46ae809798600')
p=cache/'CA_AlamedaCo_3_2021/raster.npz'
r=cache/'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/raster.npz'
with np.load(p) as pri,np.load(r) as ref:
    survey=Survey(grid,pri['ground'],pri['surface'],ref['ground'],ref['surface'],None,None,{})

offsets=np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1],[-1,-1],[1,1],[-1,1],[1,-1]])
sample=(xy[:,None]+offsets[None]).reshape(-1,2)
primary=(survey.surface(*sample.T)-survey.ground(*sample.T)).reshape(-1,len(offsets))
reference=(survey.reference_surface(*sample.T)-survey.reference_ground(*sample.T)).reshape(-1,len(offsets))
primary_max=np.max(np.where(np.isfinite(primary),primary,-np.inf),axis=1)
ref_max=np.max(np.where(np.isfinite(reference),reference,-np.inf),axis=1)

# Only establish an isolated omission when the mapped stem lacks a nearby packed stem
# or crown and independent laser flights also corroborate a crown near its published height.
building_geometries=[f[1] for f in buildings]
near_buildings=shapely.STRtree(building_geometries)
observed_paths=[f.geometry for f in scenery.features if f.kind in {'road','steps','bridge','waterway','wall'}]
near_paths=shapely.STRtree(observed_paths)
e,s=xy.T
protected=(e>=770)&(e<=820)&(s>=295)&(s<=360)
central=region & ~protected & ((e-795)**2+(s-373)**2<190**2)
center_candidates=central & ~np.isfinite(top) & np.isfinite(ground) & (stems_d>4) & (crown_distance>3) & (osm_distance>3)
measured=center_candidates & unique_ids & (heights>=4.5)&(heights<=25)&(dbh>=.1)&(dbh<=1.2)&(count==1)
survey_backed=measured & (abs(primary_max-heights)<np.maximum(2.0,heights*.22)) & (abs(ref_max-heights)<np.maximum(2.35,heights*.28))
selected=[]
for idx in np.flatnonzero(survey_backed):
    point=centers[idx]
    bd=float(point.distance(building_geometries[near_buildings.nearest(point)]))
    pd=float(point.distance(observed_paths[near_paths.nearest(point)]))
    if bd<2 or pd<1.3: continue
    row=rows[idx]
    radius=max(1.4,min(3.,heights[idx]*.24))
    selected.append({'id':row['Tree_ID'],'location':row['Location'],'botanical':row['Botanical'],'common':row['Common'],
        'xy':xy[idx].tolist(),'ground_navd88_m':float(ground[idx]),'inventory_height_m':float(heights[idx]),
        'trunk_dbh_m':float(dbh[idx]),'primary_local_top_m':float(primary_max[idx]),'heldout_local_top_m':float(ref_max[idx]),
        'distance_to_packed_stem_m':float(stems_d[idx]),'distance_to_survey_center_m':float(crown_distance[idx]),
        'distance_to_map_tree_m':float(osm_distance[idx]),'distance_to_nearest_building_m':bd,'distance_to_nearest_pedestrian_or_water_geometry_m':pd,
        'conservative_search_radius_m':radius})


def quantiles(xs):
    x=np.asarray(xs); clean=x[np.isfinite(x)]
    return np.percentile(clean,[0,25,50,75,90,95,100]).tolist() if len(clean) else []


def summarize(mask):
    modeled=np.isfinite(top)&np.isfinite(ground)&mask
    return {'inventory_trees':int(mask.sum()),'within_2m_of_packed_stem':int((mask&(stems_d<=2)).sum()),
            'within_4m_of_packed_stem':int((mask&(stems_d<=4)).sum()),'within_2m_of_osm_tree':int((mask&(osm_distance<=2)).sum()),
            'within_4m_of_survey_crown_center':int((mask&(crown_distance<=4)).sum()),'with_packed_canopy_above_stem':int(modeled.sum()),
            'modeled_minus_inventory_height_quantiles_m':quantiles((top-ground-heights)[modeled]),
            'true_measured_height_median':float(np.median(heights[mask]))}

stats={'status':'exact native and field-measurement comparison complete','place':str(place),'place_sha256':checksum(place),
    'live_layer':31,'live_records':len(records),'unique_tree_ids':len(rows),'repeated_tree_ids':sum(n>1 for n in repeats.values()),'older_layer':12,'older_records':len(old),'shared_tree_ids':len(moved),
    'live_minus_archived_position_difference_m':quantiles(moved),'different_measurement_fields':dict(fields),
    'units':{'Exact_Height':'approximate height in feet per active map popup','Exact_DBH':'trunk diameter in inches per active map popup',
             'F__of_Trunks':'number of trunks. No stem-specific diameters or circumference data.', 'crown_width':'absent'},
    'data_quality':{'distinct_botanical_strings':len({a['Botanical'] for a in rows}),
                    'height_max_ft':int(max(a['Exact_Height'] for a in rows)),'trunk_count_max':int(count.max()),
                    'missing_nonpositive_heights':int((heights<=0).sum()),'missing_nonpositive_dbh':int((dbh<=0).sum())},
    'source_raster_sha256':{'primary':checksum(p),'independent':checksum(r)},'packed_approx_stem_mesh_components':len(stems),
    'packed_canopy_chunks':len(foliage),'survey_crowns':len(crowns),
    'survey_crowns_within_2m_of_inventory':int((assign_ids[0]<=2).sum()),
    'survey_crowns_within_4m_of_inventory':int((assign_ids[0]<=4).sum()),
    'within_selection':summarize(region),'core_metric_bounds':[285,160,1070,565],'central_area':summarize(central),
    'central_geometric_omission_candidates':int(center_candidates.sum()),'central_measured_single_stem_omissions':int(measured.sum()),
    'both_flights_height_supported_candidates':int(survey_backed.sum()),'isolated_safe_mapped_candidates':len(selected),
    'candidates':sorted(selected,key=lambda row:abs(row['heldout_local_top_m']-row['inventory_height_m']))}
write_json(here/'campanile-v19/tree-overlap-review.json',stats)
print(json.dumps({k:v for k,v in stats.items() if k not in ('candidates','data_quality','units')},indent=2))
