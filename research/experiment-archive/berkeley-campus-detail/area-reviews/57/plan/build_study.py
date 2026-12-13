"""Build an offline, measured west-vestibule candidate from exact packed V4 inputs."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from shapely import STRtree, box
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import geometry_columns, once, read
from build_pilot import package
from facade_detail import cut_openings
from surveyed_crossings import checksum
from worldblox.architectural_facade import WallFrame
from worldblox.experiment import mesh_heights
from worldblox.export import write_json

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]/'47'))
from build_portal import payload_geometry

root=here.parents[2]
build=root/'ground-photo-campus-v4-verified'
place=once(build)
registered=read(here/f'registered-west-{build.name}.json')
assert registered['packed_sha256'] == checksum(place)
origin=np.asarray(read_manifest(build)['assembled_origin_east_up_south_m'])
start=np.asarray(registered['wall_start_east_south_m'])-origin[[0,2]]
axis=np.asarray(registered['station_unit_east_south'])
frame=WallFrame.from_edge(start,start+59.605417*axis)
host='r03_c07_w669491478_0_0_0_building'
wall=host+'-wall-finish'
roof=host+'-roof-finish'
proxy='Collision-'+host
road_words=('_ground','_pavers_','_concrete_','_brick_','_asphalt_','_gravel_')

def selected(name):
    return name in {wall,roof,proxy} or (name.startswith('r03_c07_') and any(word in name for word in road_words))


def painted(mesh, rgba):
    mesh.visual.vertex_colors = np.tile(rgba, (len(mesh.vertices),1))
    return mesh


def raw(triangles):
    points=np.asarray(triangles).reshape(-1,3)
    return trimesh.Trimesh(points, np.arange(len(points)).reshape(-1,3), process=False)


def world(local):
    mesh=local.copy()
    v=local.vertices
    mesh.vertices=frame.position(v[:,:2],v[:,2])
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    return mesh


def solid(limits):
    low,high=np.asarray(limits)
    return trimesh.creation.box(extents=high-low,transform=trimesh.transformations.translation_matrix((low+high)/2))


def heights(mesh, station, depth):
    points=frame.position(np.c_[station,np.zeros(len(station))],depth)[:,[0,2]]
    return mesh_heights(mesh,points)


def hit_depth(mesh, station, elevation, eye=5.):
    eyes=frame.position(np.c_[station,elevation],eye)
    directions=np.repeat([[-frame.outward[0],0,-frame.outward[1]]],len(eyes),axis=0)
    points, ids, _ = mesh.ray.intersects_location(eyes,directions,multiple_hits=False)
    result=np.full(len(station),np.nan)
    result[ids]=frame.project(points)[:,2]
    return result


geometry=payload_geometry(place,selected)
terrain_names=sorted(set(geometry)-{wall,roof,proxy})
terrain_bits={}
for key in terrain_names:
    mesh=geometry[key]
    vertices=frame.project(mesh.triangles.reshape(-1,3)).reshape(-1,3,3)
    keep=((vertices[:,:,0].max(axis=1)>=48) & (vertices[:,:,0].min(axis=1)<=61)
        & (vertices[:,:,2].max(axis=1)>=-4) & (vertices[:,:,2].min(axis=1)<=8))
    if keep.any(): terrain_bits[key]=raw(mesh.triangles[keep])
terrain=trimesh.util.concatenate(list(terrain_bits.values()))
# Reuse the exact native grade so the visual fit does not introduce a small threshold step.
# The 2018 flight independently captured the rising slab through depth -3 m, 0.42 m short of the sill.
recess=-3.417
pairs=np.asarray(registered['contemporary_pair_station_depth_m']).reshape(2,2,2)
widths=np.sort(pairs[:,:,0],axis=1)
sills=heights(terrain,widths.mean(axis=1),np.full(len(widths),recess))
assert np.isfinite(sills).all()
sill=float(sills.mean())
wall_spread=float(np.ptp(sills))
source_range=[50.94,59.56]
clear_height=3.12  # conservative local model. Photo fit measures doors, while the exact soffit height remains unobserved.
header=sill+clear_height
opening=box(source_range[0],sill-.65,source_range[1],header)
render,removed=cut_openings(geometry[wall],np.eye(4),[(frame,[opening],STRtree([opening]))])
assert abs(removed-23.66118)<.002, removed  # measured after the existing generic facade apertures

original=trimesh.Trimesh(frame.project(geometry[proxy].vertices),geometry[proxy].faces,process=True)
if original.volume<0: original.invert()
assert original.is_volume
cutter=solid(([source_range[0],sill-.65,recess],[source_range[1],header,.21]))
assert cutter.is_volume
recessed=trimesh.boolean.difference([original,cutter],engine='manifold')
assert recessed.is_volume and 20 < original.volume-recessed.volume < 120
recessed_proxy=world(recessed)

concrete=[]
piers=[]
for index, pair in enumerate(np.asarray(registered['contemporary_pier_station_depth_m']).reshape(3,2,2)):
    low,high=np.min(pair,axis=0),np.max(pair,axis=0)
    station,depth=(low+high)/2
    plinth=float(heights(terrain,[station],[depth])[0])-.11
    pier=world(solid(([low[0],plinth,low[1]],[high[0],header,high[1]])))
    assert pier.is_volume
    piers.append(pier)
# The returns and soffit line the opened volume, leaving the original roof in its own node.
for limits in (
    ([source_range[0]-.08,sill-.10,recess],[source_range[0],header,.015]),
    ([source_range[1],sill-.10,recess],[source_range[1]+.08,header,.015]),
    ([source_range[0],header,recess],[source_range[1],header+.10,.015]),
):
    concrete.append(world(solid(limits)))

metal=[]
glass=[]
frame_y=2.32

def rail(horizontal, vertical, front=recess+.069):
    metal.append(world(solid(([horizontal[0],vertical[0],front-.031],[horizontal[1],vertical[1],front]))))


def sheet(lower, upper, bottom, top):
    if upper-lower>.02 and top-bottom>.02:
        glass.append(world(solid(([lower,bottom,recess+.025],[upper,top,recess+.038]))))

# Draw both double-door frames, standing mullions, lower rails, and transom glazing.
for (low,high), grade in zip(widths,sills):
    middle=(low+high)/2
    top=grade+frame_y
    for station in (low,middle,high): rail((station-.032,station+.032),(grade,top))
    for elevation in (grade+.027,grade+1.04,top): rail((low-.032,high+.032),(elevation-.025,elevation+.025))
    for lower,upper in ((low+.034,middle-.034),(middle+.034,high-.034)):
        sheet(lower,upper,grade+.052,grade+1.015)
        sheet(lower,upper,grade+1.065,top-.026)
    sheet(low,high,top+.035,header-.025)
    rail((low-.032,high+.032),(header-.038,header-.006))
    for station in (middle-.13,middle+.13):
        metal.append(world(solid(([station-.021,grade+.94,recess+.05],[station+.021,grade+1.16,recess+.105]))))
for low,high in zip(np.r_[source_range[0],np.sort(widths[:,1])],np.r_[np.sort(widths[:,0]),source_range[1]]):
    sheet(low+.035,high-.035,sill,header-.03)
    if high-low>.12: rail((low+.01,high-.01),(sill+1.00,sill+1.09))

sweep=np.arange(5,recess+.37,-.10)
routes=[]
collision_parts=[recessed_proxy,*piers]
collision_mesh=trimesh.util.concatenate(collision_parts)
for side, interval in enumerate(widths):
    # Three longitudinal probes per entrance, separated by the radius of a standing character.
    station=np.repeat(np.linspace(np.mean(interval)-.38,np.mean(interval)+.38,3),len(sweep))
    depth=np.tile(sweep,3)
    grade=heights(terrain,station,depth).reshape(3,-1)
    assert np.isfinite(grade).all()
    max_step=float(abs(np.diff(grade,axis=1)).max())
    bad = np.argwhere(abs(np.diff(grade,axis=1)) >= .025)
    print('grade discontinuities', side, max_step, [(int(lane), float(sweep[i]), float(grade[lane,i]-grade[lane,i+1])) for lane,i in bad], flush=True)
    threshold=heights(terrain,[np.mean(interval)],[recess])[0]
    assert abs(threshold-sills[side])<1e-6 and abs(threshold-grade[:,-1]).max()<.035
    head_depth=[]
    for altitude in (.16,1.10,1.90,2.15):
        s=np.linspace(np.mean(interval)-.38,np.mean(interval)+.38,7)
        y=np.full(len(s),np.max(grade)+altitude)
        hit=hit_depth(collision_mesh,s,y)
        assert np.isfinite(hit).all() and np.max(hit)<recess+.02, hit
        head_depth.extend(hit.tolist())
    routes.append({'door_pair':side+1,'width_m':float(np.ptp(interval)),
                   'threshold_navd88_m':float(threshold+origin[1]),
                   'samples':int(grade.size),'max_adjacent_rise_10cm_m':max_step,
                   'max_threshold_delta_m':float(abs(threshold-grade[:,-1]).max()),
                   'approach_elevation_m':[float(np.min(grade)+origin[1]),float(np.max(grade)+origin[1])],
                   'first_collision_depth_m': [min(head_depth),max(head_depth)]})
outside_s=np.array([44.,47.,49.,51.,56.,59.58,59.602])
outside_height=np.array([sill+1.,sill+1.,sill+1.,header+.2,header+.2,sill+1,sill+1])
before=hit_depth(geometry[proxy],outside_s,outside_height)
after=hit_depth(recessed_proxy,outside_s,outside_height)
assert np.allclose(before,after,atol=.00008,equal_nan=True), (before,after)

colors={'concrete':(142,136,125,255),'metal':(45,39,35,255),'glass':(72,81,80,255)}
scene=trimesh.Scene()
for node, mesh in ((wall,painted(render,(151,145,133,255))),(roof,painted(geometry[roof],(138,136,123,255)))):
    scene.add_geometry(mesh,node_name=node,geom_name=node)
for name, bits in (('concrete',concrete+piers),('glass',glass),('metal',metal)):
    node=f'r03_c07_w669491478_ground_photo_west_{name}'
    scene.add_geometry(painted(trimesh.util.concatenate(bits),colors[name]),node_name=node,geom_name=node)
for name,mesh in terrain_bits.items():
    shade=(140,137,122,255) if '_ground' in name else (154,151,140,255)
    scene.add_geometry(painted(mesh,shade),node_name=name,geom_name=name)
output=here/'measured-study'
output.mkdir(exist_ok=True)
scene.export(output/'Bauer Wurster west vestibule.glb')
target=frame.position([[55.5,sill+1.6]],-1.1)[0]
eye=frame.position([[48.5,sill+1.76]],7.4)[0]
view={'id':'Bauer Wurster west vestibule','eye':(eye/.28).tolist(),'target':(target/.28).tolist(),'fov':49}
proxies={host:(np.eye(4),recessed_proxy),**{f'wurster-west-column-{i}':(np.eye(4),pier) for i,pier in enumerate(piers)}}
packed=package(scene,'Bauer Wurster west vestibule - Evidence study',output,{},[],[view],registered['packed_sha256'],collision_proxies=proxies)
packed_geo=payload_geometry(packed,lambda n:n.startswith('Collision-'))
assert set(packed_geo)=={'Collision-'+name for name in proxies}
packed_mesh=trimesh.util.concatenate(list(packed_geo.values()))
for interval in widths:
    stations=np.linspace(np.mean(interval)-.38,np.mean(interval)+.38,7)
    depth=hit_depth(packed_mesh,stations,np.full(7,sill+1.7))
    assert np.allclose(depth,recess,atol=.0001),depth

# Identify procedural window modules on the wall in the cut volume. They are absent in the local study.
overlap=Counter()
for parts,payload in streamed_values(place,{'LocalFacadePlacements','FacadeBatches'}):
    rows=json.loads(payload)
    if parts[0]=='LocalFacadePlacements': rows=rows['modules']
    for row in rows:
        if any(member in row['feature'] for member in ('w669491478','w431329071','r6415953')):
            station,y,depth=frame.project([row['xyz']])[0]
            if source_range[0]-.6<=station<=source_range[1]+.6 and sill-.6<=y<=header+.65 and abs(depth)<.25:
                overlap[row['id']]+=1

write_json(output/'study-receipt.json',{
    'status':'verified local native geometry study',
    'source_place_sha256':registered['packed_sha256'],'study_sha256':checksum(packed),
    'sources':{'contemporary_plan':registered['contemporary_plan'],'historical_plan':registered['historical_plan'],
               'ground_photo':'https://odac.berkeley.edu/wayfinding/campus-buildings/bauer-wurster-hall',
               'wide_2025_photo':'https://commons.wikimedia.org/wiki/File:2025_Bauer_Wurster_Hall-Facade-_UC_Berkeley.jpg'},
    'native_opening_station_m':source_range,'native_visual_wall_removed_m2':removed,
    'candidate_header_height_m':clear_height,'photo_supported_double_door_height_m':frame_y,
    'registered_double_door_openings_station_m':widths.tolist(),'recess_depth_m':abs(recess),
    'maximum_station_to_station_sill_delta_m':wall_spread,
    'native_collision_volume_removed_m3':float(original.volume-recessed.volume),
    'native_collision_volume_verified':recessed.is_volume,'outside_scope_retained_probes':len(before),
    'outside_scope_retained_hit_max_difference_m':float(np.nanmax(abs(before-after))),
    'routes':routes, 'potential_stock_modules_to_suppress':dict(overlap),
    'threshold_support':'Original packed approach retained; 2018 classified ground median rises from 99.50 m between -2 and 0 m to 99.57 m between -3 and -2 m. Survey coverage ends before the recessed threshold.',
    'uncertainty':'Approximate locked exterior door assembly; photo-supported door height 2.26–2.38 m, uncertain exact sill and soffit. The candidate reaches the covered exterior bay and keeps the interior blocked by a closed back proxy. Tests are offline native mesh raycasts and not Roblox physics-engine running tests.',
})
print((output/'study-receipt.json').read_text())
