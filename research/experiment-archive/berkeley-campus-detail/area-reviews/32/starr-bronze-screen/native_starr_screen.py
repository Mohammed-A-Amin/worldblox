"""Reconstruct Starr Library's measured bronze screen on the native south face."""
from collections import Counter
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import LineString, MultiPoint, box
import trimesh

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import children_by_name, geometry_columns, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.architectural_facade import WallFrame
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node, preview_document

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'07'))
from native_greek_stage import _remove_volume

FEATURE='w24024349'
HOST=f'r01_c04_{FEATURE}_0_0_0_building'
WALL=HOST+'-wall-finish'
EDGE='w24024349-e0003'
STATIONS=(11.62,47.11)
UPPER=104.21
LOWER=UPPER-32*.3048
DIVIDE=LOWER+15*.3048
DEPTH_SLOPE=.00696219
DEPTH_OFFSET=-1.01822479
BRONZE=(144,104,65,255)
DARK=(51,51,48,255)
GLASS=(91,106,110,255)
GRANITE=(161,155,143,255)
SOURCE_FILES={
    'UCB-E-NL-451.069.jpg':'https://twbta.com/wp-content/gallery/c-v-starr-east-asian-library-full/UCB-E-NL-451.069.jpg',
    'UCB-D-LEVEL-4-PLAN.jpg':'https://twbta.com/wp-content/gallery/c-v-starr-east-asian-library-full/UCB-D-LEVEL-4-PLAN.jpg',
    'UCB-D-SECTION.jpg':'https://twbta.com/wp-content/gallery/c-v-starr-east-asian-library-full/UCB-D-SECTION.jpg',
}


def _plane(station): return DEPTH_OFFSET+DEPTH_SLOPE*station


def _stock_appearance(frame, y_origin):
    left,right=STATIONS
    bottom,division,top=LOWER-y_origin,DIVIDE-y_origin,UPPER-y_origin
    def frame_point(points):
        xz=np.asarray(points,float); return frame.position(xz[:,:2],_plane(xz[:,0])+xz[:,2])
    def role(geometries,color):
        net=trimesh.util.concatenate(geometries)
        net.visual.vertex_colors=np.tile(color,(len(net.vertices),1))
        return net
    def bar(a,b,width=.035,thickness=.034,depth=.0):
        a,b=np.asarray(a,float),np.asarray(b,float)
        diff=b-a; distance=np.linalg.norm(diff)
        normal=np.array([-diff[1],diff[0]])/distance*width*.5
        mesh=trimesh.creation.box(extents=[1,1,1])
        xy=(mesh.vertices[:,:2]+.5)
        p=a+xy[:,0,None]*diff+(2*xy[:,1,None]-1)*normal
        mesh.vertices=frame_point(np.c_[p,depth+mesh.vertices[:,2]*thickness]); mesh.invert()
        return mesh
    def fill(s0,s1,y0,y1,rel,thickness):
        mesh=trimesh.creation.box(bounds=[[s0,y0,rel-thickness*.5],[s1,y1,rel+thickness*.5]])
        mesh.vertices=frame_point(mesh.vertices);mesh.invert();return mesh
    rng=np.random.default_rng(24024349)
    border=[bar((left,bottom),(right,bottom),.085,.042),bar((left,division),(right,division),.064,.050),
            bar((left,top),(right,top),.085,.042),bar((left,bottom),(left,top),.077,.046),
            bar((right,bottom),(right,top),.077,.046)]
    for x in np.linspace(left,right,12)[1:-1]:
        border.append(bar((x,bottom),(x,top),.052,.044,-.025))
    upper=[]
    vertical=np.linspace(left+.20,right-.20,77)
    for i,x in enumerate(vertical):
        x+=rng.uniform(-.13,.13)
        y=division+rng.uniform(-.1,.16)
        while y<top-.03:
            terminal=min(top,y+rng.uniform(.32,1.08)); low=max(division,y)
            if terminal>low+.025:
                upper.append(bar((x,low),(x,terminal),rng.uniform(.019,.036),.035,.012))
                if terminal<top-.12 and i+1<len(vertical):
                    target=min(right-.02,x+rng.uniform(.10,.31))
                    upper.append(bar((x,terminal),(target,terminal),.024,.036,.012))
            y=terminal+rng.uniform(.01,.105)
    ice=[]
    limit=box(left,bottom,right,division)
    sites=np.array([(x+rng.uniform(-.14,.14),y+rng.uniform(-.16,.16))
                for x in np.arange(left-.35,right+.55,.42) for y in np.arange(bottom-.30,division+.55,.43)])
    cells=shapely.get_parts(shapely.voronoi_polygons(MultiPoint(sites),extend_to=limit))
    network=shapely.get_parts(shapely.union_all(shapely.intersection(shapely.boundary(cells),limit)))
    for line in network:
        pts=shapely.get_coordinates(line)
        for a,b in zip(pts[:-1],pts[1:]):
            if np.linalg.norm(b-a)>.025:
                ice.append(bar(a,b,rng.uniform(.018,.036),.037,.011))
    # Stone returns meet the original wall plane. The measured bronze sits
    # forward of a dark backing and the photographed wide glazing bands.
    returns=[]
    for station in (left,right):
        d=_plane(station)
        returns.append(fill(station-.028,station+.028,bottom,top,-d*.5-.22,-d+.5))
    for elev in (bottom,top):
        returns.append(fill(left,right,elev-.028,elev+.028,.16,1.13))
    backdrop=[fill(left+.043,right-.043,bottom+.036,top-.036,-.43,.045)]
    windows=[]
    for f0,f1,h0,h1 in ((.008,.24,1.16,3.30),(.835,.991,1.10,3.45),(.019,.236,5.16,7.36),(.448,.989,5.20,7.45)):
        s0=left+(right-left)*f0;s1=left+(right-left)*f1
        windows.append(fill(s0,s1,bottom+h0,bottom+h1,-.394,.025))
        for x in np.linspace(s0,s1,max(3,int((s1-s0)/1.55)))[1:-1]:
            border.append(bar((x,bottom+h0),(x,bottom+h1),.042,.042,-.36))
    return {'bronze_framework':role(border,BRONZE),'bronze_bamboo':role(upper,BRONZE),
            'bronze_cracked_ice':role(ice,BRONZE),'dark_backing':role(backdrop,DARK),
            'photo_glazing_bands':role(windows,GLASS),'granite_returns':role(returns,GRANITE)}


def apply_starr_screen(place, manifest, evidence):
    place=Path(place); evidence=Path(evidence)
    origin=np.asarray(manifest['assembled_origin_east_up_south_m']); scale=manifest['meters_per_stud']
    if not np.allclose(origin,[783.0683062573597,57.,405.1282866519269],atol=1e-7,rtol=0) or scale!=.28:
        raise ValueError('Starr measured south bronze screen requires the Berkeley assembly frame')
    archive=Path('build/wall-observability'); registry=read(archive/'edges.json')['features']; edge=registry[EDGE]
    start=np.asarray(edge['start'])-origin[[0,2]]; axis=np.asarray(edge['axis'])
    frame=WallFrame.from_edge(start,start+axis*edge['length_m']); assert edge['length_m']>58
    lo,hi=STATIONS; sill,header=LOWER-origin[1],UPPER-origin[1]
    low=[lo,sill,-.44]; high=[hi,header,.6]
    conversion=place.with_name('conversion.json'); original=conversion.read_bytes(); input_sha=checksum(place)
    tree=ET.parse(place); storage=children_by_name(tree.getroot())['ReplicatedStorage']
    data=children_by_name(children_by_name(storage)['WorldbloxPreview']); value=_value(data['manifest']); meta=json.loads(value.text)
    if json.loads(original)!={'place':place.name,**meta}: raise ValueError('Starr native place and conversion differ')
    meshes=meta['meshes']; node={info['node']:info for info in meshes}; arrays=children_by_name(data['Geometry'])
    if node[WALL]['faces']!=1056 or node['Collision-'+HOST]['faces']!=56 or any('_starr_south_screen_' in ident for ident in node):
        raise ValueError('Starr current wall and collision hosts do not match the measured scope')

    def columns(info):
        return [col.astype(float) for col in geometry_columns(info,_native_blob(arrays[info['key']]))]

    def clip(info,attrs,xyzt):
        corners=frame.project(xyzt.reshape(-1,3)).reshape(-1,3,3)
        inside=((corners>np.asarray(low)) & (corners<np.asarray(high))).all(axis=2)
        if inside.all():
            return {**info,'faces':0},b'',len(corners)
        surviving,values,cuts=_remove_volume(attrs,corners,low,high)
        if not cuts:
            return None,None,0
        packed,counts=pack_corners(list(zip(values,('<f4','<f4','<f4','u1')[:len(values)],strict=True)))
        return {**info,'counts':counts,'faces':len(surviving)},packed,cuts

    old=node[WALL]; attrs=columns(old); adjusted,raw,cut_faces=clip(old,attrs,(attrs[0]+old['center'])*scale)
    if cut_faces<40: raise ValueError('Native Starr exterior no longer fills the measured screen recess')
    parts=_stock_appearance(frame,origin[1]); roof_part=node[HOST+'-roof-finish']
    footprint=[*parts.values()]
    # The bronze is above the local grade and its geometry never changes packed collision.
    probe_points=np.array([[s,y] for s in np.linspace(lo+.52,hi-.52,15) for y in np.linspace(sill+.55,header-.55,8)])
    rays=frame.position(probe_points,1.4); directions=np.repeat([[-frame.outward[0],0.,-frame.outward[1]]],len(rays),axis=0)
    old_wall=(attrs[0]+old['center'])*scale
    clipped_wall=(geometry_columns(adjusted,raw)[0].astype(float)+adjusted['center'])*scale
    for label,vertices in [('before',old_wall),('after',clipped_wall)]:
        points=vertices.reshape(-1,3)
        check=trimesh.Trimesh(points,np.arange(len(points)).reshape(-1,3),process=False)
        hits,idx,_=check.ray.intersects_location(rays,directions,multiple_hits=False)
        blocked=(frame.project(hits)[:,2]>-.44).sum()
        if (label=='before' and blocked<75) or (label=='after' and blocked!=0):
            raise ValueError(f'Starr screen wall depth clearance differs for {label}: {blocked}')
    geom=data['Geometry']; geom.remove(arrays[old['key']]); put_bytes(geom,old['key'],raw)
    meshes[meshes.index(old)]=adjusted

    kits={info['node'][4:]:info for info in meshes if info['node'].startswith('Kit-')}
    suppressed=[]; fragments={}; placings=Counter()
    def rows(placements):
        output=[]
        for row in placements:
            if row['feature']!=FEATURE:
                output.append(row);continue
            station,y,d=frame.project([row['xyz']])[0]; direction=np.asarray(row['along'])
            if not (lo-4.0<station<hi+4.0 and sill-3.0<y<header+3.0 and abs(d)<.65 and abs(frame.along@direction)>.97):
                output.append(row);continue
            template=kits[row['kit']]; attr=columns(template)
            dx,dz=direction; turn=np.array([[dx,0,-dz],[0,1,0],[dz,0,dx]])
            scale3=np.array([row.get(s,1.) for s in ('widthScale','heightScale','depthScale')])
            pos=(((attr[0]+template['center'])*scale)*scale3)@turn.T+row['xyz']
            attr[1]=(attr[1]/scale3)@turn.T
            attr[1]/=np.linalg.norm(attr[1],axis=2,keepdims=True)
            center=pos.reshape(-1,3).mean(axis=0)/scale; attr[0]=pos/scale-center
            key='starr32-kept-'+row['id']
            info,blob,change=clip({**template,'key':key,'node':key,'center':center.tolist(),'tile':'r01_c04','walkable':False},attr,pos)
            if not change:
                output.append(row);continue
            suppressed.append(row['id']);placings[row['kit']]+=1
            if info['faces']:
                put_bytes(geom,key,blob); meshes.append(info);fragments[row['id']]=info['faces']
        return output

    field=_value(data['LocalFacadePlacements']); recipe=json.loads(field.text); recipe['modules']=rows(recipe['modules']); field.text=json.dumps(recipe,separators=(',',':'))
    placement_count=len(recipe['modules'])
    for batch in children_by_name(data['FacadeBatches']).values():
        field=_value(batch); current=json.loads(field.text); updated=rows(current);placement_count+=len(updated)
        if len(current)!=len(updated): field.text=json.dumps(updated,separators=(',',':'))
    if not suppressed: raise ValueError('No Starr stock placements crossed the measured screen')

    _,_,staged,images,pack=preview_document('Starr bronze screen geometry',scale)
    for name,mesh in parts.items():
        pack_node(np.eye(4),mesh,{'vertex_colors':mesh.visual.vertex_colors},np.zeros(3),scale,staged,images,pack,
                  f'r01_c04_starr_south_screen_{name}','r01_c04')
    packed=children_by_name(staged); additions={}
    for info in pack['meshes']:
        key=info['node']+'_'+str(info['chunk']);put_bytes(geom,key,_native_blob(packed[info['key']]))
        meshes.append({**info,'key':key,'walkable':False});additions[info['node']]=additions.get(info['node'],0)+info['faces']
    meta['triangles']=sum(info['faces'] for info in meshes); value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    output=_publish(place,tree,meta,conversion,original)
    assert json.loads(next(raw for _,raw in streamed_values(place,{'manifest'})))==meta and checksum(place)==output
    return {'feature':FEATURE,'edge':EDGE,'input_place_sha256':input_sha,'place_sha256':output,'native_triangles':meta['triangles'],
        'facade_placements':placement_count,'mesh_parts':len(meshes),'mesh_triangles':additions,'bronze_span_station_m':list(STATIONS),
        'bronze_top_bottom_navd88_m':[UPPER,LOWER],'measured_frontage_offset_low_high_m':[_plane(lo),_plane(hi)],
        'facade_source_wall_clipped_triangles':cut_faces,'suppressed_existing_placements':suppressed,'retained_cut_placements':fragments,
        'replaced_placement_counts_by_kit':dict(placings),'clear_recess_samples':120,'design_screen_heights_ft':[15,17],
        'photo_and_plan_sources':{name:{'url':url,'digest':checksum(evidence/name)} for name,url in SOURCE_FILES.items()},
        'primary_lidar_reference':'https://www.fisheries.noaa.gov/inport/item/71712','independent_eave_reference':'https://www.fisheries.noaa.gov/inport/item/58957',
        'purpose':'South exterior bronze screens and recessed glazing. Pattern strands and backing depth are approximated. Packed building collision and exterior paths retain their original geometry.'}


if __name__=='__main__':
    print(json.dumps(apply_starr_screen(Path(sys.argv[1]),read_manifest(Path(sys.argv[2])),Path(__file__).parent),indent=2))
