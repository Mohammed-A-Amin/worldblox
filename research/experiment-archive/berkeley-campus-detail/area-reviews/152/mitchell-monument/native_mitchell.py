"""Replay the registered Campanile Esplanade Mitchell Fountain."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

TILE='r02_c05'
NAME=TILE+'_Mitchell-Fountain'
DATE='https://news.berkeley.edu/2017/05/26/campus-memorials-honor-veterans/'
RESTORATION='https://news.berkeley.edu/2014/09/02/a-splendid-esplanade-major-overhaul-beneath-campanile/'


def stone_material():
    random=np.random.default_rng(152)
    samples=np.clip(176+random.normal(0,7,(512,512)),0,255).astype('uint8')
    stone=Image.fromarray(np.repeat(samples[:,:,None],3,axis=2))
    return PBRMaterial(baseColorTexture=stone,metallicRoughnessTexture=Image.new('RGB',(8,8),(255,218,0)),
                       metallicFactor=1.,roughnessFactor=1.)


def engraved_material(stone):
    # The front and rear inscriptions are copied from photos of the actual monument.
    texture=Image.new('RGB',(1024,1024))
    for x,y in ((0,0),(0,512),(512,0),(512,512)):
        texture.paste(stone.baseColorTexture,(x,y))
    draw=ImageDraw.Draw(texture)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Times New Roman.ttf',39)
    texts=(('JOHN MITCHELL','WAS ARMORER FROM','1895 TO 1904'),
           ('THIS FOUNTAIN WAS','ERECTED BY THE','UNIVERSITY CADETS','MAY 1905'))
    for x,lines in zip((256,768),texts):
        for i,line in enumerate(lines):
            py=39+i*32
            draw.text((x+1,py+1),line,anchor='mm',font=font,fill=(202,200,196))
            draw.text((x,py),line,anchor='mm',font=font,fill=(99,98,95))
    return PBRMaterial(baseColorTexture=texture,metallicRoughnessTexture=stone.metallicRoughnessTexture,
                       metallicFactor=1.,roughnessFactor=1.)


def raw_mesh(corners):
    rows=np.asarray(corners).reshape(-1,3)
    return trimesh.Trimesh(rows,np.arange(len(rows)).reshape(-1,3),process=False)


def shaft_mesh(bottom, high, top=.302, base=.337):
    # West, north (bronze mount), east, south. The granite shaft tapers from base to cap.
    low=np.array([[-base,bottom,base],[-base,bottom,-base],[base,bottom,-base],[base,bottom,base]])
    upper=np.array([[-top,high,top],[-top,high,-top],[top,high,-top],[top,high,top]])
    vertices=[];faces=[];uv=[]
    for i,(u,v) in enumerate(((0,.5),(0,0),(.5,.5),(.5,0))):
        nxt=(i+1)%4
        k=len(vertices)
        vertices.extend((low[i],low[nxt],upper[nxt],upper[i]))
        faces.extend(((k,k+2,k+1),(k,k+3,k+2)))
        uv.extend(((u+.004,v+.004),(u+.496,v+.004),(u+.496,v+.496),(u+.004,v+.496)))
    i=len(vertices);vertices.extend(upper);faces.extend(((i,i+2,i+1),(i,i+3,i+2)))
    uv.extend(((.56,.08),(.90,.08),(.90,.40),(.56,.40)))
    shaft=trimesh.Trimesh(vertices,faces,process=False)
    shaft.visual=TextureVisuals(uv=np.array(uv),material=engraved_material(stone_material()))
    return shaft


def bronze_attachment():
    # Photo-measured overall silhouette and scallop depth. The restored creature's small
    # sculptural details are approximated with a curved head and fins.
    n=28;t=np.linspace(0,np.pi,n); y=.892+.014*np.cos(12*t)
    lip=np.c_[.25*np.cos(t),y,-.301-.219*np.sin(t)]
    inner=np.c_[.23*np.cos(t),y-.015,-.302-.196*np.sin(t)]
    foot=np.c_[.145*np.cos(t),.744+np.zeros(n),-.303-.108*np.sin(t)]
    vertices=np.vstack([lip,inner,foot,[0,.821,-.356],[0,.744,-.344]])
    faces=[]
    for i in range(n-1):
        j=i+1
        faces.extend([(i,j,i+n),(j,j+n,i+n),(i,i+2*n,j),(j,i+2*n,j+2*n),
                      (i+n,j+n,3*n),(i+2*n,3*n+1,j+2*n)])
    bowl=trimesh.Trimesh(vertices,faces,process=False); bowl.fix_normals()
    def oval(center,radii):
        obj=trimesh.creation.icosphere(subdivisions=2)
        obj.vertices*=radii; obj.apply_translation(center)
        return obj
    head=oval([0,1.009,-.355],[.072,.075,.061])
    fins=[oval([i*.047,1.083,-.342],[.013,.045,.019]) for i in (-1,1)]
    mouth=oval([0,.985,-.403],[.036,.024,.041])
    wings=[oval([i*.102,.948,-.346],[.093,.034,.032]) for i in (-1,1)]
    bronze=trimesh.util.concatenate([bowl,head,mouth,*fins,*wings])
    material=PBRMaterial(doubleSided=True,baseColorTexture=Image.new('RGB',(8,8),(62,85,69)),
                         metallicRoughnessTexture=Image.new('RGB',(8,8),(255,134,154)),metallicFactor=1.,roughnessFactor=1.)
    bronze.visual=TextureVisuals(uv=bronze.vertices[:,[0,1]],material=material)
    return bronze


def apply_mitchell_fountain(place, manifest, evidence, *, freeze=False):
    place=Path(place); evidence=Path(evidence); origin=np.array(manifest['assembled_origin_east_up_south_m'])
    fit=read(evidence/'mitchell-fit.json'); mapped=read(evidence/'map-controls.json')
    center=np.asarray(fit['orb_center_east_south_up_m']); radius=fit['orb_radius_m']
    es=center[:2]; local_map=np.asarray(mapped['center'])
    if not np.array_equal(origin,mapped['origin']) or manifest['meters_per_stud']!=.28 or not .7<np.linalg.norm(es-local_map)<1.7:
        raise ValueError('Mitchell artwork has a different map frame')
    old_hash=checksum(place); conversion=place.with_name('conversion.json'); old=conversion.read_bytes()
    tree=ET.parse(place); storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest']); meta=json.loads(value.text)
    if json.loads(old)!={'place':place.name,**meta}:
        raise ValueError('Mitchell native place and sidecar disagree')
    geometry=payload['Geometry']; arrays=children_by_name(geometry)
    controls=[]; signatures={}
    for entry in meta['meshes']:
        if entry['node'] not in {TILE+'_ground',TILE+'_pavers_4',TILE+'_brick_2'} or not entry.get('walkable'):
            continue
        stored=_native_blob(arrays[entry['key']]); buf=geometry_columns(entry,stored)[0].astype(float)
        positions=(buf+entry['center'])*.28+origin
        bounds=((positions[:,:,[0,2]].min(axis=1)<es+2)&(positions[:,:,[0,2]].max(axis=1)>es-2)).all(axis=1)
        if bounds.any():
            controls.extend(positions[bounds])
            signatures[f"{entry['node']}:{entry['chunk']}"]=sha256(stored).hexdigest()
    signature_file=evidence/'mitchell-stock.json'
    if freeze and not signature_file.exists():
        signature_file.write_text(json.dumps(signatures,indent=2))
    if not controls or signatures!=read(signature_file):
        raise ValueError('The measured Mitchell base no longer matches its paving')
    a=np.arange(48)*2*np.pi/48; directions=np.c_[np.cos(a),np.sin(a)]
    ground=raw_mesh(controls)
    ring=mesh_heights(ground,es+directions*1.05)
    base=mesh_heights(ground,es+np.array([[-.32,0],[.32,0],[0,-.32],[0,.32],[0,0]]))
    if not np.isfinite(np.r_[base,ring]).all() or np.ptp(ring)>.12:
        raise ValueError('The esplanade approach or foundation failed')
    floor=float(np.median(base))
    orb_center=np.array([0,center[2]-floor,0])
    cap=float(orb_center[1]-radius+.012)
    sphere=trimesh.creation.icosphere(subdivisions=4,radius=radius).apply_translation(orb_center)
    foot=trimesh.creation.box(extents=[.78,.084,.78]).apply_translation([0,.018,0])
    bevel=trimesh.creation.box()
    upper=bevel.vertices[:,1]>0
    bevel.vertices[:,[0,2]] *= np.where(upper,.70,.78)[:,None]
    bevel.vertices[:,1]=np.where(upper,.107,.06)
    base_stone=trimesh.util.concatenate((foot,bevel))
    shaft=shaft_mesh(.095,cap)
    stone=stone_material()
    for body in (sphere,base_stone):
        body.visual=TextureVisuals(uv=body.vertices[:,[0,2]]*1.35,material=stone)
    collider=trimesh.creation.box(extents=[.76,cap+.024,.76]).apply_translation([0,(cap-.024)/2,0])
    bodies={NAME+'-granite-orb':sphere,NAME+'-base':base_stone,NAME+'-engraved-shaft':shaft,
            NAME+'-bronze-clamshell':bronze_attachment(),'Collision-'+NAME:collider}
    shift=np.array([es[0],floor,es[1]])
    _,_,stage_geom,stage_images,staged=preview_document('Mitchell Fountain',.28)
    for name,body in bodies.items():
        pack_node(np.eye(4),body,{'vertex_normals':body.vertex_normals},shift-origin,.28,stage_geom,stage_images,staged,name,TILE)
    textures=children_by_name(stage_images)
    for key,dimension in staged['images'].items():
        if key not in meta['images']:
            put_bytes(payload['Images'],key,_native_blob(textures[key]))
            meta['images'][key]=dimension
    meshes=children_by_name(stage_geom); mesh_faces={}; orb=None
    for entry in staged['meshes']:
        label=entry['node']; key='mitchell152-'+label
        if entry['chunk']!=1 or key in arrays:
            raise ValueError('Mitchell monument does not fit a native chunk or is already applied')
        blob=_native_blob(meshes[entry['key']])
        vis=(geometry_columns(entry,blob)[0].astype(float)+entry['center'])*.28+origin
        if label.endswith('-orb'):
            orb=vis.reshape(-1,3)
        coll=label.startswith('Collision-')
        if coll:
            corners,ix=np.unique(vis.reshape(-1,3),axis=0,return_inverse=True)
            if not trimesh.Trimesh(corners,ix.reshape(-1,3),process=False).is_volume:
                raise ValueError('Mitchell collider is open')
        put_bytes(geometry,key,blob)
        meta['meshes'].append({**entry,'key':key,'walkable':coll,**({'collisionProxy':True} if coll else {})})
        mesh_faces[label]=entry['faces']
    held=np.asarray(fit['heldout_points_east_south_up_m'])
    held=held[np.linalg.norm(held[:,:2]-es,axis=1)<.34][:,[0,2,1]]
    held[:,1]+=fit['heldout_pavement_vertical_shift_m']
    error=cKDTree(orb).query(held)[0]
    if len(held)!=1 or float(error[0])>.065 or len(mesh_faces)!=5:
        raise ValueError('Packed granite orb failed its independent return')
    meta['triangles']=sum(entry['faces'] for entry in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    result=_publish(place,tree,meta,conversion,old)
    if checksum(place)!=result or json.loads(next(v for _,v in streamed_values(place,{'manifest'})))!=meta:
        raise ValueError('Mitchell place failed native reopen')
    return {'landmark':'Mitchell Fountain (4.0 ball)','source_place_sha256':old_hash,'place_sha256':result,
            'tile':TILE,'mesh_triangles':mesh_faces,'native_mesh_parts':len(meta['meshes']),'native_triangles':meta['triangles'],
            'position_east_south_m':es.tolist(),'osm_position_correction_m':float(np.linalg.norm(es-local_map)),
            'orb_diameter_m':radius*2.,'top_above_plaza_m':float(orb[:,1].max()-floor),
            'orb_2021_fit_samples':fit['orb_primary_fit_samples'],'orb_2021_median_residual_m':fit['orb_median_error_m'],
            'independent_older_orb_returns':len(held),'independent_packed_orb_residual_m':float(error[0]),
            'surrounding_approach_ray_count':len(ring),'surrounding_approach_height_range_m':float(np.ptp(ring)),
            'collision_footprint_m':[.76,.76],'source_links':[DATE,RESTORATION,'https://www.openstreetmap.org/node/260556516'],
            'limits':'Granite pedestal profile and bronze carving use photographic proportions. The former fountain is static.'}


if __name__=='__main__':
    print(json.dumps(apply_mitchell_fountain(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).resolve().parent,
          freeze='--freeze' in sys.argv),indent=2))
