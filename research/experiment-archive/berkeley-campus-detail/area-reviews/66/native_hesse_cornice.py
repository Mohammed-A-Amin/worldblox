"""Replay the north Hesse cornice from paired survey roof points and two ground views."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles, points
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FEATURE='w24025438'
EDGE=FEATURE+'-e0001'
TILE='r00_c04'
HOST=f'{TILE}_{FEATURE}_0_0_0_building'
NODE=HOST+'_north_cornice'
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
SCALE=.28
SPAN=(.65,35.65)
SOURCES={
    HERE/'img_0372-original.jpg':'1bc27589f2dd53cdf298301a9c693f473031f35f28b08fb711d660acf16152c9',
    HERE/'img_0373-original.jpg':'3dd0d609d8065bf79d751b6c54b7c290a43cdc4c652adedeb14430e86fc75ff6',
    HERE/'full-width/primary_lidar.npy':'6d4ff7d8f6212890f70bc5b23106df9d22d2433d24b1aa0d40dff1218db2ec25',
    HERE/'full-width/evaluation_only_lidar.npy':'11e752da9258837eecd3559203fc12edc5bcbf6bc6af15b87858b4382c4c665f',
    ROOT/'build/wall-observability/edges.json':'2a5fa47d0a3da6b0789f4d15fa1464695f11c7e9a67199db8d236c5d2dbb770b',
}


def _top_samples(label):
    scan=np.load(HERE/'full-width'/f'{label}.npy')
    station, depth, elevation, classification, first, returns=scan.T
    valid=((classification==6)|((classification==1)&(first==1)&(returns==1)))
    valid &= ((station>=SPAN[0]) & (station<=SPAN[1]) & (depth>=-1.5) &
              (depth<=-.72) & (elevation>=107.43) & (elevation<=107.66))
    return scan[valid,:3]


def _design(station,depth):
    return np.column_stack((np.ones(len(station)),station-18,depth+1.1))


def _surface(edge, data):
    # LiDAR fixes the sloped cap. The trim depths and dentil repeat approximate
    # the relief seen in the ground views; they are not additional measurements.
    a=np.linalg.lstsq(_design(*data[:,:2].T),data[:,2],rcond=None)[0]
    profile=[(-1.47,0.00),(-.67,0.00),(-.67,-.12),(-.73,-.12),
             (-.73,-.25),(-.96,-.25),(-.96,-.62),(-1.30,-.62),
             (-1.30,-1.04),(-1.47,-1.04)]
    depths, drops=np.asarray(profile).T
    sites=np.repeat(SPAN,len(depths))
    d=np.tile(depths,2)
    y=_design(sites,d)@a+np.tile(drops,2)
    vertex=points(edge,sites,d,y)
    front=[(i,(i+1)%len(profile)) for i in range(len(profile))]
    half=len(profile)
    faces=[face for i,j in front for face in ((i,j,j+half),(i,j+half,i+half))]
    # A concave side profile uses 4 rectangles for its two end caps.
    rings=((0,1,2,3),(0,3,4,5),(0,5,6,7),(0,7,8,9))
    for side in (0,half):
        for i,j,k,m in rings:
            faces.extend(((side+i,side+j,side+k),(side+i,side+k,side+m)))
    cornice=trimesh.Trimesh(vertex,faces,process=True)
    trimesh.repair.fix_normals(cornice)
    if not cornice.is_watertight or cornice.volume<=0:
        raise ValueError('Hesse cornice cap is invalid')
    axis, outward=(np.asarray(edge[k]) for k in ('axis','outward'))
    pose=np.eye(4)
    pose[:3,0]=[axis[0],0,axis[1]]
    pose[:3,2]=[outward[0],0,outward[1]]
    dentils=[]
    for station in np.arange(SPAN[0]+.10,SPAN[1]-.10,.17):
        depth=-.925
        height=(_design(np.array([station]),np.array([depth]))@a)[0]-.505
        tooth=trimesh.creation.box(extents=[.072,.18,.09])
        transform=pose.copy()
        transform[:3,3]=points(edge,np.array([station]),np.array([depth]),np.array([height]))[0]
        dentils.append(tooth.apply_transform(transform))
    cornice.visual.vertex_colors=np.tile([163,161,147,255],(len(cornice.vertices),1))
    for tooth in dentils:
        tooth.visual.vertex_colors=np.tile([147,145,132,255],(len(tooth.vertices),1))
    return trimesh.util.concatenate([cornice,*dentils]),a,len(dentils)


def replay_hesse_cornice(place,manifest):
    place=Path(place)
    if manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN):
        raise ValueError('Hesse requires its original Berkeley frame')
    for path,digest in SOURCES.items():
        if checksum(path)!=digest:
            raise ValueError(f'Hesse photo or LiDAR differs: {path}')
    edge=json.loads((ROOT/'build/wall-observability/edges.json').read_bytes())['features'][EDGE]
    construction=_top_samples('primary_lidar')
    validation=_top_samples('evaluation_only_lidar')
    surface,model,dentils=_surface(edge,construction)
    source_sha=checksum(place)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    tree=ET.parse(place)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest'])
    metadata=json.loads(value.text)
    if metadata['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**metadata}:
        raise ValueError('Hesse native package and conversion differ')
    if any(r['node']==NODE for r in metadata['meshes']):
        raise ValueError('Hesse cornice already exists')
    arrays=children_by_name(payload['Geometry'])
    roof,= (r for r in metadata['meshes'] if r['node']==HOST+'-roof-finish')
    wall,= (r for r in metadata['meshes'] if r['node']==HOST+'-wall-finish')
    coords=lambda r: ORIGIN+(geometry_columns(r,_native_blob(arrays[r['key']]))[0]+r['center'])*SCALE
    roof_mesh=from_triangles(coords(roof))
    wall_mesh=from_triangles(coords(wall))
    host=trimesh.util.concatenate([roof_mesh,wall_mesh])
    upper=points(edge,*[validation[:,i] for i in range(3)])
    stations=np.linspace(SPAN[0]+.1,SPAN[1]-.1,70)
    depths=np.full(len(stations),-1.40)
    starts=points(edge,stations,depths,np.full(len(stations),112))
    down=np.broadcast_to([0.,-1.,0.],starts.shape)
    attached, indices, _=roof_mesh.ray.intersects_location(starts,down,multiple_hits=False)
    bottom=(_design(stations[indices],depths[indices])@model)-1.04
    if len(attached)!=len(stations) or float((attached[:,1]-bottom).min())<.035:
        raise ValueError('Current Hesse roof does not anchor the cornice body')
    _, _, geo, imgs, new=preview_document('Hesse North Cornice',SCALE)
    surface.apply_translation(-ORIGIN)
    pack_node(np.eye(4),surface,{'vertex_colors':surface.visual.vertex_colors},np.zeros(3),SCALE,
              geo,imgs,new,NODE,None)
    entry,=new['meshes']
    blob=_native_blob(children_by_name(geo)[entry['key']])
    entry={**entry,'key':NODE+'_1','walkable':False}
    if entry['key'] in arrays or entry['maps']:
        raise ValueError('Hesse cornice key or texture data differs')
    _verify_mesh(entry,blob,metadata)
    packed=(geometry_columns(entry,blob)[0]+entry['center'])*SCALE
    if not np.allclose(packed,surface.triangles,rtol=0,atol=3e-5):
        raise ValueError('Hesse cornice moved during packing')
    cap=from_triangles(packed+ORIGIN)
    modeled=trimesh.util.concatenate([host,cap])
    before,after=[float(trimesh.proximity.closest_point(m,upper)[1].mean()) for m in (host,modeled)]
    if len(validation)<30 or after>.12 or before-after<.45:
        raise ValueError('Hesse cornice fails the independent 2018 roof grade')
    eyes=points(edge,stations,np.full(len(stations),15.0),np.full(len(stations),99.1))
    outer=np.full(len(stations),-.70)
    targets=points(edge,stations,outer,_design(stations,outer)@model-.08)
    hits,idx,_=modeled.ray.intersects_location(eyes,targets-eyes,multiple_hits=False)
    depths_hit=(hits[:,[0,2]]-edge['start'])@edge['outward']
    visible=int(np.count_nonzero((depths_hit<-.55)&(hits[:,1]>107.34)))
    if len(idx)!=len(eyes) or visible<66:
        raise ValueError(f'Current Hesse host occludes the new cornice ({visible}/{len(eyes)} visible)')
    put_bytes(payload['Geometry'],entry['key'],blob)
    metadata['meshes'].append(entry)
    metadata['triangles']+=entry['faces']
    value.text=json.dumps(metadata,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,metadata,conversion,prior)
    return {'feature':FEATURE,'edge':EDGE,'input_place_sha256':source_sha,'place_sha256':digest,
            'mesh_triangles':{NODE:entry['faces']},'span_m':SPAN[1]-SPAN[0],
            'construction_samples':len(construction),'older_survey_samples':len(validation),
            'mae_before_m':before,'mae_after_m':after,'roof_attachment_probes':len(attached),
            'ground_level_view_probes':visible,'dentils':dentils,'new_collision':False,
            'estimated_profile':'Molding shape, dentil sizes, position and count, and color approximate two ground images.',
            'retained_openings':'Ground photos do not yet register the apertures to reliable horizontal survey landmarks.',
            'sources':['https://odac.berkeley.edu/wayfinding/campus-buildings/hesse-hall'],
            'evidence_hashes':{str(path.relative_to(ROOT)):digest for path,digest in SOURCES.items()}}
