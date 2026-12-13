"""Replay a survey-fitted Senior Hall gable and photo-supported exterior."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
FEATURE='w25887540'
EDGE=FEATURE+'-e0001'
HOST='r02_c07_w25887540_0_0_0_building'
DOOR=12251571601
ORIGIN=np.asarray([783.0683062573597,57.,405.1282866519269])
SCALE=.28
ROOF_S=(-.60,25.43)
ROOF_X=(1.61,12.39)
WALL_S=(.06,25.07)
BASE=98.0
LOG_DIAMETER=.508
SOURCES={
    'southwest-2009.jpg':'4809483d702fbbcc50bd6f4a2d85623de548be13b98752836420bd01e0dba84f',
    'preservation.pdf':'e8a4a473e7b17a06211d6b4c68813281e9a4e3af4530d587aade5b70756268a2',
    'nomination.pdf':'8c74647804b817589ce11c95708954829ff6ec52a4feed8b466928cb0417edd8',
    'survey/primary_lidar.npy':'be267538a6ff7dc63366ce89c1f0c8a34442698bc9e01e1ddd0ed43d3231d1d9',
    'survey/evaluation_only_lidar.npy':'8de4f316d710e211ddd7f9e38792823a0e40b46772a6b6bfd154891416e5be70',
}
BARK=(84,52,37,255)
CUT=(120,85,62,255)
TRIM=(68,47,36,255)
GLASS=(56,66,60,255)
ROOF_COLOR=(100,81,65,255)


def roof_height(model,s,x):
    ridge,south,north,top,longitudinal=model
    return top+(s-13)*longitudinal-np.maximum((x-ridge)*south,(ridge-x)*north)


def flight(name):
    a=np.load(HERE/'survey'/f'{name}.npy')
    s,x,y,cls,first,returns=a.T
    keep=((cls==6)|((cls==1)&(first==1)&(returns==1)))&(s>=1.35)&(s<=24.9)&(x>=ROOF_X[0])&(x<=ROOF_X[1])
    # Fix the physical roof component with the nominal field scale derived from both roof slopes.
    keep &= (abs(y-roof_height([7.1,.65,.65,106.4,0],s,x))<.55)
    return a[keep,:3]


def plane_fit(controls):
    s,x,y=controls.T
    central=(s>=2)&(s<24)&(x>2.35)&(x<11.4)
    model=np.asarray([7.1,.61,.64,106.3,0])
    for window in (.5,.23,.16):
        take=central&(abs(y-roof_height(model,s,x))<window)
        model=least_squares(lambda p:y[take]-roof_height(p,s[take],x[take]),model,loss='huber',f_scale=.07).x
    return model,int(np.count_nonzero(take))


def wood_box(lo,hi,color):
    mesh=trimesh.creation.box(np.subtract(hi,lo))
    mesh.apply_translation((np.asarray(lo)+hi)*.5)
    mesh.visual.vertex_colors=np.tile(color,(len(mesh.vertices),1))
    return mesh


def log(a,b,radius,index):
    mesh=trimesh.creation.cylinder(radius=radius,segment=[a,b],sections=10)
    axis=(np.asarray(b)-a)/np.linalg.norm(np.asarray(b)-a)
    end=(abs(mesh.face_normals@axis)>.8)
    colors=np.tile(BARK,(len(mesh.faces),1))
    colors[end]=CUT
    shade=((np.arange(len(mesh.faces))*7+index*11)%11)-5
    colors[:,:3]=np.clip(colors[:,:3]+shade[:,None]*2,0,255)
    mesh.visual.face_colors=colors
    return mesh


def gable_solid(model,span,cross,bottom,color):
    r=model[0]
    u,v=span
    west=np.array([[u,bottom,cross[0]],[u,roof_height(model,u,cross[0]),cross[0]],
                   [u,roof_height(model,u,r),r],[u,roof_height(model,u,cross[1]),cross[1]],
                   [u,bottom,cross[1]]])
    east=west.copy()
    east[:,0]=v
    east[1:4,1]=roof_height(model,v,east[1:4,2])
    triangles=[(0,1,2),(0,2,4),(4,2,3),(5,7,6),(5,9,7),(9,8,7)]
    for i in range(5):
        j=(i+1)%5
        triangles.extend(((i,j,j+5),(i,j+5,i+5)))
    m=trimesh.Trimesh(np.concatenate([west,east]),triangles,process=False)
    trimesh.repair.fix_normals(m)
    m.visual.vertex_colors=np.tile(color,(len(m.vertices),1))
    return m


def roof_mesh(model):
    a,b=ROOF_S
    north,south=ROOF_X
    ridge=model[0]
    layers=[]
    for x0,x1 in ((north,ridge),(ridge,south)):
        top=np.asarray([[a,roof_height(model,a,x0),x0],[b,roof_height(model,b,x0),x0],
                        [b,roof_height(model,b,x1),x1],[a,roof_height(model,a,x1),x1]])
        bottom=top-[0,.16,0]
        faces=[(0,2,1),(0,3,2),(4,5,6),(4,6,7)]
        for i in range(4):
            j=(i+1)%4
            faces.extend(((i,j,j+4),(i,j+4,i+4)))
        panel=trimesh.Trimesh(np.concatenate([top,bottom]),faces,process=False)
        trimesh.repair.fix_normals(panel)
        panel.visual.vertex_colors=np.tile(ROOF_COLOR,(8,1))
        layers.append(panel)
    return trimesh.util.concatenate(layers)


def timber_exterior(model,door_station,door_cross,threshold,door_width,door_height):
    ridge=model[0]
    north,south=ridge-np.asarray([32*.3048/2,-32*.3048/2])
    west,east=WALL_S
    west_window=(door_cross-1.30,door_cross+1.30)
    aperture_y=(threshold+door_height+.26,threshold+door_height+2.06)
    long_y=(101.45,102.87)
    parts=[]
    # Four side walls are built out of round, projecting logs with inset cut ends.
    pitch=.465
    for i,y in enumerate(np.arange(BASE+.21,106.3,pitch)):
        for s in (west,east):
            depth=(model[3]+(s-13)*model[4]-y-.055)
            a=max(north-.18,ridge-depth/model[2]); b=min(south+.18,ridge+depth/model[1])
            if b-a<.30:
                continue
            split=[]
            if s==west:
                if threshold-.05<y+.23 and y-.23<threshold+door_height:
                    split.append((door_cross-door_width*.5-.06,door_cross+door_width*.5+.06))
                if aperture_y[0]<y+.23 and y-.23<aperture_y[1]:
                    split.append(west_window)
            cut=max(split,key=lambda k:k[1]-k[0],default=None)
            pairs=[(a,b)] if cut is None else [(a,cut[0]),(cut[1],b)]
            for lo,hi in pairs:
                if hi-lo>.20:
                    parts.append(log([s,y,lo],[s,y,hi],LOG_DIAMETER*.5,i))
        if y+.18<long_y[0]:
            for x in (north,south):
                parts.append(log([west-.46,y,x],[east+.30,y,x],LOG_DIAMETER*.5,i))
    for x in (north,south):
        # The historic record and both views show a continuous row of subdivided casements.
        a,b=west+.35,east-.25
        lo,hi=long_y
        parts.append(wood_box([a,lo,x-.056],[b,hi,x+.056],GLASS))
        for y in (lo,(lo+hi)*.5,hi):
            parts.append(wood_box([a,y-.043,x-.10],[b,y+.043,x+.10],TRIM))
        for s in np.linspace(a,b,33):
            bar=.06 if abs((s-a)/(b-a)*32%4)<.05 else .026
            parts.append(wood_box([s-bar,lo,x-.10],[s+bar,hi,x+.10],TRIM))
        top=min(roof_height(model,west,x),roof_height(model,east,x))-.12
        parts.append(wood_box([west,hi,x-.14],[east,top,x+.14],BARK))
    for y in [aperture_y[0],aperture_y[1],*np.linspace(*aperture_y,5)[1:-1]]:
        parts.append(wood_box([west-.11,y-.036,west_window[0]],[west+.09,y+.036,west_window[1]],TRIM))
    for x in np.linspace(*west_window,7):
        parts.append(wood_box([west-.12,aperture_y[0],x-.037],[west+.09,aperture_y[1],x+.037],TRIM))
    parts.append(wood_box([west-.045,aperture_y[0],west_window[0]],[west+.08,aperture_y[1],west_window[1]],GLASS))
    a=door_cross-door_width*.5
    b=door_cross+door_width*.5
    for i,(u,v) in enumerate(zip(np.linspace(a,b,8),np.linspace(a,b,8)[1:])):
        parts.append(wood_box([door_station-.10,threshold,u+.005],
                              [door_station+.06,threshold+door_height,v-.005],(122-i%3*6,67,43,255)))
    for lo,hi in [(a-.06,a+.025),(b-.025,b+.06)]:
        parts.append(wood_box([door_station-.13,threshold,lo],[west+.14,threshold+door_height+.08,hi],TRIM))
    parts.append(wood_box([door_station-.13,threshold+door_height,a-.06],
                          [west+.14,threshold+door_height+.09,b+.06],TRIM))
    return trimesh.util.concatenate(parts),(float(north),float(south))


def _strip_generic_facade(payload):
    values=[(payload['LocalFacadePlacements'],True)]
    if 'FacadeBatches' in payload:
        values.extend((child,False) for child in children_by_name(payload['FacadeBatches']).values())
    edits=[]
    removed=[]
    for obj,embedded in values:
        value=_value(obj)
        content=json.loads(value.text)
        entries=content['modules'] if embedded else content
        remove=[row['id'] for row in entries if row['feature']==FEATURE]
        if not remove:
            continue
        kept=[row for row in entries if row['feature']!=FEATURE]
        removed.extend(remove)
        if embedded:
            content['modules']=kept
        edits.append((value,content if embedded else kept))
    return edits,removed


def replay_senior_cabin(place, manifest):
    place=Path(place)
    if manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN):
        raise ValueError('Senior Hall requires the original Berkeley frame')
    for path,digest in SOURCES.items():
        if checksum(HERE/path)!=digest:
            raise ValueError(f'Senior Hall evidence changed: {path}')
    feature,=(row for row in manifest['features'] if row['id']==FEATURE)
    door,=(d for p in feature['pieces'] for d in p.get('mapped_doors',[]) if d['osm_node']==DOOR)
    edge=json.loads((ROOT/'build/wall-observability/edges.json').read_bytes())['features'][EDGE]
    along,inward,start=(np.asarray(edge[k]) for k in ('axis','outward','start'))
    inward=-inward
    xy=np.asarray(door['east_south_m'])-start
    ds,dx=float(xy@along),float(xy@inward)
    threshold=float(door['threshold_elevation_m'])
    if abs(ds)>.14 or not (5<dx<6.5):
        raise ValueError('Senior Hall mapped west doorway drifted')
    transform=np.eye(4)
    transform[:3,0]=[along[0],0,along[1]]
    transform[:3,2]=[inward[0],0,inward[1]]
    transform[:3,3]=[start[0],0,start[1]]-ORIGIN

    current,construction=plane_fit(flight('primary_lidar'))
    old,_=plane_fit(flight('evaluation_only_lidar'))
    if construction<1000 or abs(current[0]-old[0])>.25 or abs(current[3]-old[3])>.22:
        raise ValueError('Senior Hall surveys disagree on the gable')
    if max(abs(current[1:3]-old[1:3]))>.06:
        raise ValueError('Senior Hall surveys disagree on the roof pitch')
    finish,cross=timber_exterior(current,ds,dx,threshold,door['width_m'],door['height_m'])
    roof=roof_mesh(current)
    if not (roof.bounds[0][0]<finish.bounds[0][0] and roof.bounds[1][0]>finish.bounds[1][0]):
        raise ValueError('Senior roof must overhang both log ends')
    foundation=wood_box([WALL_S[0],BASE,cross[0]],[WALL_S[1],threshold,cross[1]],TRIM)
    collision=gable_solid(current,WALL_S,cross,BASE,[255,255,255,255])
    candidates={HOST:foundation,HOST+'-wall-finish':finish,HOST+'-roof-finish':roof,'Collision-'+HOST:collision}
    door_node=HOST.replace('_0_0_0_building','_0_1_0_mapped_doors')

    source_sha=checksum(place)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    tree=ET.parse(place)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest'])
    native=json.loads(value.text)
    if native['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**native}:
        raise ValueError('Senior native conversion differs')
    arrays=children_by_name(payload['Geometry'])
    keys={row['node']:row for row in native['meshes'] if row['node'] in set(candidates)|{door_node}}
    if keys.keys()!=set(candidates)|{door_node}:
        raise ValueError('Senior native building, door and collision hosts are missing')
    if keys[HOST+'-roof-finish']['faces']!=3:
        raise ValueError('Senior Hall no longer has the baseline flat roof')
    mesh_blobs={}
    for node,m in candidates.items():
        _, _, geo, imgs, packed=preview_document(node,SCALE)
        authored={} if node.startswith('Collision-') else {'vertex_colors':m.visual.vertex_colors}
        pack_node(transform,m,authored,np.zeros(3),SCALE,geo,imgs,packed,node,None)
        entry,=packed['meshes']
        raw=_native_blob(children_by_name(geo)[entry['key']])
        target=keys[node]
        updated={**entry,'key':target['key'],'walkable':target['walkable']}
        if target.get('collisionProxy'):
            updated['collisionProxy']=True
        _verify_mesh(updated,raw,native)
        mesh_blobs[node]=(updated,raw)
    roof_node=HOST+'-roof-finish'
    def corners(entry,raw):
        return (geometry_columns(entry,raw)[0]+entry['center'])*SCALE
    before=from_triangles(corners(keys[roof_node],_native_blob(arrays[keys[roof_node]['key']])))
    after=from_triangles(corners(*mesh_blobs[roof_node]))
    validate=flight('evaluation_only_lidar')
    s,x,y=validate.T
    mask=((s>=ROOF_S[0]+.1)&(s<=ROOF_S[1]-.1)&(x>ROOF_X[0]+.07)&(x<ROOF_X[1]-.07))
    station_points=trimesh.transform_points(validate[mask][:,[0,2,1]],transform)
    errors={k:list(map(float,trimesh.proximity.closest_point(m,station_points)[1])) for k,m in [('before',before),('after',after)]}
    mae={key:float(np.mean(vals)) for key,vals in errors.items()}
    if len(station_points)<120 or mae['after']>.25 or mae['before']-mae['after']<.50:
        raise ValueError(f'Senior Hall roof does not improve on the legacy native package: {mae}')
    facade=from_triangles(corners(*mesh_blobs[HOST+'-wall-finish']))
    sight=np.array([[ds-.85,threshold+height,dx+offset]
                    for height in (.3,1.2,1.9) for offset in (-.3,0,.3)])
    eyes=trimesh.transform_points(sight,transform)
    view=np.broadcast_to(transform[:3,0],eyes.shape)
    door_hits, _, _=facade.ray.intersects_location(eyes,view,multiple_hits=False)
    door_stations=trimesh.transform_points(door_hits,np.linalg.inv(transform))[:,0]
    if len(door_hits)!=len(sight) or not np.allclose(door_stations,ds-.10,rtol=0,atol=.02):
        raise ValueError('New Senior Hall door leaf does not meet the mapped approach')
    edits,removed=_strip_generic_facade(payload)
    for item, layout in edits:
        item.text=json.dumps(layout,separators=(',',':'),allow_nan=False)
    old_count=sum(r['faces'] for r in keys.values())
    new_count=sum(r['faces'] for r,_ in mesh_blobs.values())
    native['meshes']=[mesh_blobs[r['node']][0] if r['node'] in mesh_blobs else r for r in native['meshes'] if r['node']!=door_node]
    native['triangles']+=new_count-old_count
    payload['Geometry'].remove(arrays[keys[door_node]['key']])
    for node,(entry,raw) in mesh_blobs.items():
        payload['Geometry'].remove(arrays[keys[node]['key']])
        put_bytes(payload['Geometry'],entry['key'],raw)
    value.text=json.dumps(native,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,native,conversion,prior)
    return {'feature':FEATURE,'input_place_sha256':source_sha,'place_sha256':digest,
            'mesh_triangles':{node:r['faces'] for node,(r,_) in mesh_blobs.items()},
            'net_triangles':new_count-old_count,'suppressed_generic_facade_ids':removed,
            'roof':{'primary_ridge_side_height_m':[float(current[0]),float(current[3])],
                    'independent_ridge_side_height_m':[float(old[0]),float(old[3])],
                    'construction_returns':construction,'older_roof_validation_count':len(station_points),
                    'mae_m':mae,'modeled_span_m':ROOF_S[1]-ROOF_S[0]},
            'west_door':{'source_osm_node':DOOR,'camera_placement_estimate':False,
                         'threshold_elevation_m':threshold,'mapped_approach':door['threshold_approach_way'],
                         'modeled_opening_width_m':door['width_m'],'modeled_opening_height_m':door['height_m'],
                         'approach_to_door_probes':len(door_hits)},
            'details':'Redwood log diameter and wall width use National Register dimensions. Course irregularity, casement subdivisions, door-leaf paneling, overhang, trim and colors are visual approximations. Historic full length and the photo stairs were held.',
            'sources':['https://old.berkeleyheritage.com/2023%20Awards%20Splash%20for%20website.pdf#page=5',
                       'https://npgallery.nps.gov/GetAsset/9831f512-9f36-4567-94e9-106eac71b4dd#page=2',
                       'https://commons.wikimedia.org/wiki/File:Senior_Hall_(Berkeley,_CA).JPG'],
            'source_hashes':SOURCES}
