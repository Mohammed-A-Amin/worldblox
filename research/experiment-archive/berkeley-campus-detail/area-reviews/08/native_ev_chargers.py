"""Add the two surveyed solar charging canopies in Foothill Lot."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Point, Polygon
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import linear_colors
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
GROUND_NODE = 'r01_c09_asphalt_0'
BASE_M = np.array([18,7.5])*.3048


def solid(points, color):
    vertices = np.asarray(points)
    faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    mesh = trimesh.Trimesh(vertices,faces,process=False)
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual.vertex_colors = np.repeat(linear_colors([[*color,255]]),len(vertices),axis=0)
    return mesh


def mesh_from(triangles):
    points = triangles.reshape(-1,3)
    return trimesh.Trimesh(points,np.arange(len(points)).reshape(-1,3),process=False)


def make_station(row, anchors, survey, asphalt, origin):
    outline = np.array(row['outline_east_south_m'][:-1])-origin[[0,2]]
    yard = Polygon(outline)
    point = np.asarray(anchors['assembled_m'])[[0,2]]
    native = float(mesh_heights(asphalt,point[None])[0])
    if not np.isfinite(native) or abs(native-anchors['assembled_m'][1])>.02 or not yard.contains(Point(point)):
        raise ValueError('Foothill solar charging anchor differs from the native parking lot')
    observed_xy = np.asarray(survey['xy'])-origin[[0,2]]
    observed_y = np.asarray(survey['surface_2021'])-origin[1]
    hits = observed_y - (np.asarray(survey['ground_2021'])-origin[1]) > 2.3
    observed_xy, observed_y = observed_xy[hits], observed_y[hits]
    center = outline.mean(axis=0)
    def design(xy):
        xy = np.asarray(xy)-center
        return np.c_[xy,np.ones(len(xy))]
    plane, *_ = np.linalg.lstsq(design(observed_xy),observed_y,rcond=None)
    residual=abs(design(observed_xy)@plane-observed_y)
    if len(observed_y)<10 or np.mean(residual)>.18 or np.max(residual)>.38:
        raise ValueError(f'No stable canopy plane at {row["id"]}')
    def at(xz, y): return np.column_stack((xz[:,0],y,xz[:,1]))
    def slab(xz, top, depth, color):
        return solid(np.r_[at(xz,top-depth),at(xz,top)],color)
    # The source outline and airborne observations determine the canopy and tilt.
    roof_top = design(outline)@plane
    roof = slab(outline,roof_top,.12,(222,226,230))
    axis = outline[2]-outline[1]
    axis /= np.linalg.norm(axis)
    across = np.array([axis[1],-axis[0]])
    def rect(center, length, width):
        u,v = axis*length/2, across*width/2
        return center+np.array([-u-v,-u+v,u+v,u-v])
    pad = rect(center,*BASE_M)
    pad_y = mesh_heights(asphalt,pad)
    hulls=[]
    placed_pad = np.isfinite(pad_y).all() and np.ptp(pad_y)<.38
    if placed_pad:
        hulls.append(slab(pad,pad_y+.06,.13,(100,107,109)))
    def panel_station(s,t):
        return (1-s)*((1-t)*outline[0]+t*outline[1])+s*((1-t)*outline[3]+t*outline[2])
    panels=[]
    for i in range(6):
        for j in range(2):
            a,b=(i+.035)/6,(i+.965)/6
            c,d=(j+.035)/2,(j+.965)/2
            part=np.array([panel_station(a,c),panel_station(a,d),panel_station(b,d),panel_station(b,c)])
            panels.append(slab(part,design(part)@plane+.012,.013,(23,42,61)))
    mast = rect(point,.19,.21)
    mast_top = float((design([point])@plane)[0])-.115
    mast_body=slab(mast,np.full(4,mast_top),mast_top-native+.01,(232,234,230))
    cabinet = rect(point-axis*.14,.69,.38)
    cabinets=slab(cabinet,np.full(4,native+.94),.87,(230,232,229))
    hulls.extend((mast_body,cabinets))
    canopy=trimesh.util.concatenate([roof,*panels])
    structure=trimesh.util.concatenate(hulls)
    return (canopy,structure),dict(id=row['id'],charging_anchor=anchors['id'],roof_cells=len(observed_y),
                fitted_roof_error_m=float(residual.mean()),roof_height_range_above_asphalt_m=(roof_top-native).tolist(),
                asphalt_contact_m=native+origin[1],base_pad_m=BASE_M.tolist() if placed_pad else None)


def replay_ev_chargers(place,manifest):
    place=Path(place)
    conversion=place.with_name('conversion.json')
    prior=conversion.read_bytes()
    inputs=json.loads((HERE/'foothill-ev-anchors.json').read_text())
    observations=json.loads((HERE/'canopy-survey-readback.json').read_text())
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    if not np.array_equal(origin,inputs['transform']['assembled_origin_east_up_south_m']):
        raise ValueError('Foothill chargers require their original campus coordinate frame')
    tree=ET.parse(place)
    parent=children_by_name(tree.getroot())['ReplicatedStorage']
    nodes=children_by_name(children_by_name(parent)['WorldbloxPreview'])
    value=_value(nodes['manifest']); meta=json.loads(value.text)
    if meta['metersPerStud']!=.28 or json.loads(prior)!={'place':place.name,**meta}:
        raise ValueError('The native place and scale must match the Foothill inputs')
    arrays=children_by_name(nodes['Geometry'])
    asphalt,=[r for r in meta['meshes'] if r['node']==GROUND_NODE]
    points=geometry_columns(asphalt,_native_blob(arrays[asphalt['key']]))[0]
    ground=mesh_from((points+asphalt['center'])*.28)
    _,_,geo,maps,staged=preview_document('Foothill solar charging',.28)
    receipts=[]
    for row,anchor,survey in zip(inputs['canopy_plan_candidates'],inputs['anchors'],observations,strict=True):
        if row['closest_charger_id']!=anchor['id'] or row['id']!=survey['id']:
            raise ValueError('The Foothill survey was assigned to a different unit')
        meshes,receipt=make_station(row,anchor,survey,ground,origin)
        for role,mesh in zip(('solar_canopy','solar_support'),meshes,strict=True):
            name=f'r01_c09_{row["id"]}_{role}'
            if any(r['node']==name for r in meta['meshes']):
                raise ValueError('The Foothill solar model is already placed')
            pack_node(np.eye(4),mesh,{'vertex_colors':mesh.visual.vertex_colors},np.zeros(3),.28,geo,maps,staged,name,None)
        receipts.append(receipt)
    packed=children_by_name(geo)
    for row in staged['meshes']:
        key=f'{row["node"]}-{row["chunk"]}'
        blob=_native_blob(packed[row['key']])
        _verify_mesh(row,blob,meta)
        put_bytes(nodes['Geometry'],key,blob)
        meta['meshes'].append({**row,'key':key,'walkable':row['node'].endswith('_solar_support')})
    meta['triangles']=sum(row['faces'] for row in meta['meshes'])
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    digest=_publish(place,tree,meta,conversion,prior)
    return dict(place_sha256=digest,units=receipts,mesh_triangles={r['node']:r['faces'] for r in staged['meshes']},
        source_urls=inputs['source_urls']+['https://efiling.energy.ca.gov/GetDocument.aspx?DocumentContentId=23642&tn=211980#page=24'],
        limit='Canopy outlines and tilt are measured. Support and cabinet proportions and panel subdivisions are approximate. The tracker is shown at the 2021 survey angle. A base pad only appears where the native parking surface supports its full footprint.')
