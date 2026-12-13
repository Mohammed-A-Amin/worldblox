"""Fit a small, non-overlapping central campus tree batch to two survey flights."""
from pathlib import Path
from collections import defaultdict
import sys

import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely import LineString, MultiPoint, Point
import trimesh

from audit_native_routes import furniture_free_geometry, tile_surfaces
from audit_native_walls import read_manifest
from benchmark_native import geometry_columns, load_place, once, read
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers

here=Path(__file__).resolve().parents[1]
root=here.parents[1]
build=root/(sys.argv[1] if len(sys.argv)>1 else 'ground-photo-campus-v8-verified')
output=(here/sys.argv[2]) if len(sys.argv)>2 else here
output.mkdir(exist_ok=True)
max_count=int(sys.argv[3]) if len(sys.argv)>3 else 18
excluded={row['id'] for row in read(here/'central-berkleaf-evidence.json')['trees']} if output!=here else set()
place=once(build)
man=read_manifest(build); origin=np.asarray(man['assembled_origin_east_up_south_m']); grid=Grid(man['bounds_wsen'])
triangles,buildings=[],None
buildings,scenery,map_pins=load_map(grid,Path('.cache/osm'),building_passages=True)
assert map_pins['responses_sha256']==read(build/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
built=shapely.union_all([item[1] for item in buildings])
road=shapely.union_all([f.geometry for f in scenery.features if f.kind in {'road','steps','bridge','waterway','wall'}])
point_rows=[v['attributes'] for v in read(here/'layer31-tree-measurements.json')]
locations={v['Tree_ID']:(v['Longitude'],v['Latitude']) for v in point_rows}
points=np.asarray(grid.project(*np.transpose(list(locations.values())))).T
nearest=cKDTree(points)
point_ids=list(locations)
survey=prepare_survey(grid,Path('.cache/worldblox'),source='alameda',imagery=True)
meta,_,blobs,_,_=load_place(place); tiles=list(grid.tiles())
index=shapely.STRtree([tile.polygon for tile in tiles])
by_index=furniture_free_geometry(meta,blobs,origin,index)
catalog={tile.key:by_index[i] for i,tile in enumerate(tiles)}
stock=defaultdict(list)
for row in meta['meshes']:
    fields=row['node'].split('_')
    if len(fields)>2 and (fields[2] in {'foliage','branches'} or (fields[2]=='berkleaf' and fields[-1]=='crown')):
        p=(geometry_columns(row,blobs[row['key']])[0].astype(float)+row['center'])*meta['metersPerStud']+origin
        xy=p.reshape(-1,3)
        stock[row['node'][:7]].append(trimesh.Trimesh(xy,np.arange(len(xy)).reshape(-1,3),process=False))
stock={tile:trimesh.util.concatenate(parts) for tile,parts in stock.items()}
terrain_cache={}
why=defaultdict(list)

def painted(mesh,colors):
    rgba=np.asarray(colors)
    mesh.visual.vertex_colors=np.repeat(rgba[None],len(mesh.vertices),axis=0) if rgba.ndim==1 else rgba
    return mesh


def stick(a,b,radius0,radius1):
    a,b=np.asarray(a),np.asarray(b); direction=b-a; length=np.linalg.norm(direction)
    frame=trimesh.geometry.align_vectors([0,0,1],direction/length)
    n=9; angles=np.arange(n)*2*np.pi/n
    rings=np.vstack([np.c_[np.cos(angles)*r,np.sin(angles)*r,np.full(n,h)] for h,r in ((0,radius0),(length,radius1))])
    rings=np.vstack((rings,[0,0,0],[0,0,length])); faces=[]
    for k in range(n):
        j=(k+1)%n; faces.extend([(k,j,k+n),(j,j+n,k+n),(2*n,j,k),(2*n+1,k+n,j+n)])
    return trimesh.Trimesh(trimesh.transform_points(rings,frame)+a,faces,process=False)


def crown_mesh(silhouette, center, stem, floor, height, botanical, ident):
    angles=np.arange(20)*2*np.pi/20
    directions=np.c_[np.cos(angles),np.sin(angles)]
    perimeter=[]
    for direction in directions:
        cut=silhouette.intersection(LineString([center,center+direction*8]))
        coordinates=shapely.get_coordinates(cut)
        if len(coordinates)<2: raise ValueError('Tree crown center has no radial extent')
        perimeter.append(coordinates[np.argmax(np.linalg.norm(coordinates-center,axis=1))]-center)
    # Canopy height comes from Berkleaf and its plan extent comes from the observed mask.
    # The vertical profile and branch pattern use broad botanical form priors.
    pine=botanical.startswith(('Pinus ','Thuja ','Chamaecyparis '))
    magnolia=botanical.startswith('Magnolia ')
    if pine:
        rings=[(.43,.56),(.50,.82),(.62,1.),(.76,.83),(.90,.43),(.96,.23)]
        shade=(59,82,53)
    elif magnolia:
        rings=[(.38,.32),(.47,.77),(.63,1.),(.76,.88),(.89,.62),(.96,.30)]
        shade=(65,91,48)
    else:
        rings=[(.43,.28),(.50,.66),(.65,.94),(.74,1.),(.88,.74),(.96,.44)]
        shade=(80,107,62)
    rng=np.random.default_rng(ident)
    vertices=[]; colors=[]; stone=np.asarray(shade)
    n=len(angles)
    for vertical,diameter in rings:
        factor=np.clip(diameter*(1+rng.uniform(-.075,.06,n)),.03,1)
        xz=center+np.asarray(perimeter)*factor[:,None]
        elev=floor+height*(vertical+rng.uniform(-.025,.025,n))
        vertices.extend(np.c_[xz[:,0],elev,xz[:,1]])
        band=np.asarray(stone+19*(vertical-.4)+rng.uniform(-12,12,(n,1))).clip(0,255).astype('u1')
        colors.extend(np.c_[band,np.full(n,255)])
    lower=len(vertices); vertices.append([center[0],floor+height*rings[0][0],center[1]]); colors.append([*shade,255])
    upper=len(vertices); vertices.append([center[0],floor+height,center[1]]); colors.append([*(stone+24),255])
    faces=[]
    for k in range(n):
        j=(k+1)%n
        faces.append((lower,k,j));faces.append((upper,(len(rings)-1)*n+j,(len(rings)-1)*n+k))
        for idx in range(len(rings)-1):
            a,b,c,d=idx*n+k,idx*n+j,(idx+1)*n+k,(idx+1)*n+j
            faces.extend(((a,c,b),(b,c,d)))
    mesh=trimesh.Trimesh(vertices,faces,process=False);mesh.fix_normals()
    if not mesh.is_volume: raise ValueError('Native crown envelope must be closed')
    return painted(mesh,colors)

source=read(output/'tree-overlap-review.json'); scene=trimesh.Scene(); selected=[]; added=[]
for row in sorted(source['candidates'],key=lambda row: row['location']!='The Campanile'):
    if len(selected)==max_count: break
    if row['id'] in excluded: continue
    ident=row['id']; xy=np.asarray(row['xy']); h=row['inventory_height_m']; pt=Point(xy)
    tile,= [t for t in grid.tiles() if t.polygon.covers(pt)]
    if not tile.polygon.buffer(-5).covers(pt):
        why['tile_border_or_no_packed_ground'].append(ident); continue
    radius=min(4.5,max(2.25,h*.30),row['distance_to_nearest_building_m']-.6)
    sample=raster_centers([*(xy-radius),*(xy+radius)],1,(.5,.5))
    d=np.linalg.norm(sample-xy,axis=1); sample=sample[d<=radius]; d=d[d<=radius]
    g=survey.ground(*sample.T); s=survey.surface(*sample.T)-g
    s0=survey.reference_surface(*sample.T)-survey.reference_ground(*sample.T)
    red=survey.color(*sample.T)[:,0].astype(float); nir=survey.nir(*sample.T).astype(float)
    _, owner=nearest.query(sample)
    named=np.asarray([point_ids[i]==ident for i in owner])
    material=(nir>red) & ((nir-red) >= .26*(nir+red))
    observed=(s>max(2.,.43*h)) & (s<1.24*h+1.1) & material & named
    validated=np.isfinite(s0) & (s0>max(2.,.33*h)) & (s0<1.30*h+1.1)
    if observed.sum()<5 or (observed&validated).sum()<4:
        why['too_few_two_flight_vegetation_cells'].append(ident); continue
    measured=sample[observed&validated]
    silhouette=MultiPoint(measured).convex_hull.buffer(.36,join_style='mitre')
    if silhouette.geom_type!='Polygon' or silhouette.area<2.1 or pt.distance(silhouette)>.90 or silhouette.intersects(built):
        why['unsupported_or_blocked_footprint'].append(ident); continue
    if any(shape.distance(silhouette)<.10 for shape in added):
        why['another_measured_crown_keeps_this_gap'].append(ident);continue
    center=np.array(silhouette.centroid.coords[0])
    if tile.key not in terrain_cache:
        terrain_cache[tile.key]=tile_surfaces(catalog[tile.key]['ground'],blobs,origin,meta['metersPerStud'])
    floor=float(mesh_heights(terrain_cache[tile.key],xy[None])[0])
    if not np.isfinite(floor):
        why['no_packed_ground'].append(ident);continue
    crown=crown_mesh(silhouette,center,xy,floor,h,row['botanical'],ident)
    # Exact packed check: the real crown must occupy mostly new air at the source footprint, and
    # the stem and conservative full crown envelope must stay away from mapped obstructions.
    xz=raster_centers(silhouette.bounds,.45,(.225,.225)); xz=xz[shapely.intersects_xy(silhouette,*xz.T)]
    old=mesh_heights(stock[tile.key],xz) if tile.key in stock else np.full(len(xz),np.nan)
    overlap=int(np.isfinite(old).sum())
    if len(xz)<8 or overlap:
        why['existing_native_crown_overlap'].append(ident);continue
    root_radius=row['trunk_dbh_m']*.5
    if pt.buffer(root_radius+.42).intersects(road):
        why['trunk_too_close_to_mapped_approach'].append(ident);continue
    route_points=xz[shapely.intersects_xy(road,*xz.T)]
    clearance=None
    if len(route_points):
        floors=[body for entries in catalog[tile.key].values() if (body:=tile_surfaces(entries,blobs,origin,meta['metersPerStud'])) is not None]
        floor_samples=mesh_heights(trimesh.util.concatenate(floors),route_points)
        upside=crown.copy();upside.vertices[:,1]*=-1;upside.invert()
        low=-mesh_heights(upside,route_points)
        finite=np.isfinite(low)&np.isfinite(floor_samples)
        if finite.any(): clearance=float((low[finite]-floor_samples[finite]).min())
        if clearance is None or clearance<2.75:
            why['footpath_headroom'].append(ident);continue
    trunk=stick([xy[0],floor-.08,xy[1]],[*(np.r_[xy[0]+(center[0]-xy[0])*.20,floor+h*.73,xy[1]+(center[1]-xy[1])*.20])],root_radius,root_radius*.16)
    branches=[trunk]
    boundary=np.asarray(silhouette.exterior.coords)[:-1]
    for step in range(min(5,len(boundary))):
        direction=boundary[int(step*len(boundary)/min(5,len(boundary)))]-center
        tip=center+.75*direction
        branches.append(stick([xy[0],floor+h*(.48+.027*step),xy[1]], [tip[0],floor+h*(.62+.025*(step%3)),tip[1]],root_radius*.24,root_radius*.055))
    part_prefix=f'{tile.key}_berkleaf_{ident}'
    scene.add_geometry(painted(trimesh.util.concatenate(branches),(104,83,63,255)).apply_translation(-origin),node_name=part_prefix+'_trunk')
    scene.add_geometry(crown.apply_translation(-origin),node_name=part_prefix+'_crown')
    added.append(silhouette)
    selected.append({**row,'tile':tile.key,'stem_ground_navd88_m':floor,'estimated_crown_plan_m2':float(silhouette.area),
                     'support_2021_cells':int(observed.sum()),'both_flights_supported_cells':len(measured),
                     'old_canopy_overlap_samples':overlap,'canopy_samples':len(xz),'minimum_packed_path_clearance_m':clearance,
                     'placement_method':'Berkleaf location and measured trunk diameter, two-flight NDVI crown outline and approximate species vertical profile',
                     'canopy_bounds_east_south_m':list(silhouette.bounds)})
assert len(selected)>0,dict(why)
asset=output/'central-berkleaf-observed-trees.glb'; scene.export(asset)
write_json(output/'central-berkleaf-evidence.json',{
    'source_place_sha256':checksum(place),'asset_sha256':checksum(asset),'origin_m':origin.tolist(),
    'tree_count':len(selected),'node_count':len(scene.graph.nodes_geometry),'trees':selected,'withheld':dict(why),
    'source_tree_capture_sha256':checksum(here/'layer31-tree-measurements.json'),
    'rules':'Both airborne LiDAR flights support each added crown and NAIP near-infrared supports vegetation. Inventory controls stem and approximate height. Actual crown shape is estimated from observed plan envelope.',
    'source_links':['https://berkleaf.com/about/','https://services2.arcgis.com/iq8zYa0SRsvIFFKz/arcgis/rest/services/TreePoints_MultipatchCurrent/FeatureServer/31','https://www.arcgis.com/home/item.html?id=2c47b6bcb1954c28a91302d282c2c74a'],
})
print([(r['id'],r['common'],r['both_flights_supported_cells'],r['old_canopy_overlap_samples'],r['minimum_packed_path_clearance_m']) for r in selected]); print(dict(why))
