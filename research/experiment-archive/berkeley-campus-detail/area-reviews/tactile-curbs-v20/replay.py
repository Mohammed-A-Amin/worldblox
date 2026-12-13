"""Add native tactile plates only at map-observed lowered crossings with support."""
import base64
from collections import Counter, defaultdict
from pathlib import Path
import json
import runpy
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from audit_native_routes import furniture_free_geometry, tile_surfaces
from audit_native_walls import streamed_values
from benchmark_native import children_by_name, geometry_columns, load_place, once, read, virtual_blobs
from merge_checked_native import field, folder_body, open_mapping, serialized, write_with_edits
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.studio_preview import pack_node, preview_document

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'ground-photo-campus-v20-verified'
TRIAL=runpy.run_path('research/transfer/tactile-paving/trial.py')
OUTPUT=HERE/'Berkeley - Mapped Curb Warning Panels.rbxlx'


def compact_section(center, across, away, uv_center, profile, width, depth):
    """Model cap and sides. The panel conceals the bottom of each stud."""
    u0,v0=uv_center
    joint=.001 if width==.3 else 0
    base=trimesh.creation.box(extents=(width-joint,.006,depth-joint))
    base.apply_translation([u0,-.001,v0])
    angles=np.arange(6)*np.pi/3
    radial=np.column_stack((np.cos(angles),np.sin(angles)))
    rings=np.vstack([np.c_[radial[:,0]*radius,np.repeat(y,6),radial[:,1]*radius]
                     for radius,y in ((.012,.002),(.006,.007))])
    edges=np.arange(6)
    following=np.roll(edges,-1)
    faces=np.vstack([np.c_[edges,edges+6,following],
                     np.c_[following,edges+6,following+6],
                     np.c_[np.repeat(6,4),np.arange(8,12),np.arange(7,11)]])
    block=[]
    for i in range(round(width/.06)):
        u=u0+(i+.5-round(width/.06)/2)*.06
        for j in range(round(depth/.06)):
            v=v0+(j+.5-round(depth/.06)/2)*.06
            block.append(trimesh.Trimesh(rings+[u,0,v],faces,process=False))
    mesh=trimesh.util.concatenate([base,*block])
    u,y,v=mesh.vertices.T.copy()
    a,b,h=profile
    mesh.vertices=np.column_stack((center[0]+across[0]*u+away[0]*v,
                                 h+a*u+b*v+y,center[1]+across[1]*u+away[1]*v))
    if np.linalg.det(np.column_stack((across,away)))<0:
        mesh.invert()
    return mesh


def probe_domes(center,away):
    across=np.array([-away[1],away[0]])
    return np.asarray([center+u*across+v*away for u in np.arange(20)*.06-.57
                       for v in np.arange(10)*.06-.27])


def packed_geometry(meta, data, rows, origin):
    pieces=[]
    for row in rows:
        verts=(geometry_columns(row,data[row['key']])[0].astype(float).reshape(-1,3)+row['center'])*meta['metersPerStud']+origin
        faces=np.arange(len(verts)).reshape(-1,3)
        pieces.append(trimesh.Trimesh(verts,faces,process=False))
    return trimesh.util.concatenate(pieces)


def main():
    TRIAL['panel'].__globals__['section_mesh']=compact_section
    source=once(BASE)
    frame=read(BASE/'Rebuilt/geometry/manifest.json')
    grid=Grid(frame['bounds_wsen'],frame['tile_size_m'])
    origin=np.asarray(frame['assembled_origin_east_up_south_m'])
    tiles=list(grid.tiles())
    idx=shapely.STRtree([t.polygon for t in tiles])
    sites=TRIAL['approaches'](BASE/'Rebuilt/geometry',grid)
    full,_,blobs,_,_=load_place(source)
    scale=full['metersPerStud']
    layers=furniture_free_geometry(full,blobs,origin,idx)
    _,_,geometry,images,meta=preview_document('Observed tactile curb nodes',scale)
    cache={}
    skipped=Counter()
    retained={}
    for nid,(anchor,away) in sorted(sites.items()):
        owners=idx.query(shapely.Point(anchor).buffer(1.6),predicate='within')
        if len(owners)!=1:
            skipped['near or outside a tile boundary']+=1
            continue
        i=int(owners[0])
        tile=tiles[i].key
        if i not in cache:
            local=[row for row in layers[i]['route'] if any(f'_{v}_' in row['node']
                   for v in ('concrete','pavers','asphalt','brick'))]
            cache[i]=(tile_surfaces(local,blobs,origin,scale),
                      tile_surfaces(layers[i]['ground'],blobs,origin,scale))
        paved,earth=cache[i]
        if paved is None or earth is None:
            skipped['missing nearby paving or terrain']+=1
            continue
        result=TRIAL['panel'](anchor,away,paved,True)
        if isinstance(result,str):
            skipped[result]+=1
            continue
        mesh,center,fit,_,seam=result
        probes=probe_domes(center,away)
        ground=mesh_heights(earth,probes)
        pavement=mesh_heights(paved,probes)
        caps=mesh_heights(mesh,probes)
        if (not np.isfinite([ground,pavement,caps]).all()
            or np.min(caps-np.maximum(pavement,ground))<.004
            or np.max(caps-pavement)>.009):
            skipped['occluded or uncovered panel']+=1
            continue
        if any(f'_tactile_curb_{nid}' in row['node'] for row in full['meshes']):
            skipped['existing native panel']+=1
            continue
        name=f'{tile}_tactile_curb_{nid}'
        retained[name]={'osm_node':nid,'tile':tile,'center_east_south':center.tolist(),
                        'direction_away':away.tolist(),'fit_error_m':fit,
                        'section_seam_m':seam,'matched_domes':len(probes),
                        'probes':probes,'surface':np.maximum(pavement,ground)}
        first=len(meta['meshes'])
        pack_node(np.eye(4),mesh,{'vertex_colors':mesh.visual.vertex_colors},-origin,scale,
                  geometry,images,meta,name,None)
        for row in meta['meshes'][first:]:
            tmp=row['key']
            final=f'tactile-{nid}-{row["chunk"]}'
            child=children_by_name(geometry)[tmp]
            child.find('Properties/string[@name="Name"]').text=final
            row.update(key=final,walkable=False)
    if not retained:
        raise ValueError(f'No observed curb panels could fit the packed native approaches: {skipped}')
    assert not meta['images']
    with open_mapping(source) as source_xml:
        lo,hi,inventory=field(source_xml,'manifest')
        inventory['meshes'].extend(meta['meshes'])
        inventory['triangles']=sum(item['faces'] for item in inventory['meshes'])
        insert=folder_body(source_xml,'Geometry')
        raw=b''.join(ET.tostring(item,encoding='utf-8') for item in geometry)
        write_with_edits(source_xml,OUTPUT,[(lo,hi,serialized(inventory)),(insert,insert,raw)])
    _,raw=next(streamed_values(OUTPUT,{'manifest'}))
    packed=json.loads(raw)
    keys=part_keys(packed,retained)
    if keys!=part_keys(inventory,retained):
        raise ValueError('Packed warning panel inventory changed')
    data=virtual_blobs(geometry)
    payload=defaultdict(dict)
    for (_,key,chunk),value in streamed_values(OUTPUT,{'Geometry'},keys=keys):
        payload[key][chunk]=value
    atoms={k:base64.b64decode(''.join(v[i] for i in sorted(v)),validate=True) for k,v in payload.items()}
    if atoms!=data:
        raise ValueError('Warning panel buffers differ after native readback')
    for node,rec in retained.items():
        rows=[r for r in packed['meshes'] if r['node']==node]
        bottom=rec.pop('surface')
        offsets=mesh_heights(packed_geometry(packed,atoms,rows,origin),rec.pop('probes'))-bottom
        if not np.isfinite(offsets).all() or not (.004<offsets.min()<=offsets.max()<.009):
            raise ValueError(f'Panel does not clear its native surface: {node}')
        rec['visible_height_range_m']=[float(offsets.min()),float(offsets.max())]
    spec={'key':'mapped-tactile-warning-panels','baseline':str(source),'patch':str(OUTPUT),
          'patch_sha256':checksum(OUTPUT),'nodes':r'^r\d+_c\d+_tactile_curb_\d+$'}
    write_json(HERE/'receipt.json',{'status':'verified','listed_curb_nodes':len(sites),'panels':retained,
        'retained':len(retained),'rejected':dict(skipped),'added_native_triangles':sum(r['faces'] for r in meta['meshes']),
        'presence_source':'OpenStreetMap tactile_paving=yes and lowered or flush curb at an outdoor crossing',
        'estimate':'Panel orientation uses crossing heading, size and domes use the existing Berkeley warning panel trial. Physical dimensions and color are estimated.',
        'merge_spec':spec})
    print(len(retained),'verified mapped curb panels',sum(r['faces'] for r in meta['meshes']),'triangles',flush=True)


def part_keys(metadata, nodes):
    return {r['key'] for r in metadata['meshes'] if r['node'] in nodes}


if __name__=='__main__':
    main()
