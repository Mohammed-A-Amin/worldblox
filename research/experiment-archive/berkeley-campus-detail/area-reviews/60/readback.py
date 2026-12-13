"""Read the Gilman Hall native payload and check local ground/survey coverage."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from benchmark_native import children_by_name, geometry_columns, once, virtual_blobs
from worldblox.grid import Grid

HALO = 32  # Fixed survey-raster halo in worldblox.survey.

HERE = Path(__file__).resolve().parent
folder = HERE.parents[1] / 'ground-photo-campus-v2'
place = once(folder)
conversion = json.loads((place.parent / 'conversion.json').read_text())
manifest = json.loads((folder / 'Rebuilt/geometry/manifest.json').read_text())
origin = np.array(manifest['assembled_origin_east_up_south_m'])
entries = {e['key']: e for e in conversion['meshes'] if '_w24025037_' in e['node']}
native = {}
root = ET.parse(place).getroot()
package = children_by_name(children_by_name(root)["ReplicatedStorage"])["WorldbloxPreview"]
geometry = children_by_name(children_by_name(package)["Geometry"])
virtual_blobs_subset = {}
for key in entries:
    selected = ET.Element("Item")
    selected.append(geometry[key])
    virtual_blobs_subset.update(virtual_blobs(selected))
for key, blob in virtual_blobs_subset.items():
    entry = entries[key]
    vertices = origin + (geometry_columns(entry, blob)[0].astype(float) + entry['center']) * conversion['metersPerStud']
    native[key] = vertices
assert native.keys() == entries.keys()

osm_file = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
elements = json.loads(osm_file.read_text())['elements']
way = next(item for item in elements if item['type'] == 'way' and item['id'] == 24025037)
nodes = {item['id']: item for item in elements if item['type'] == 'node' and item['id'] in way['nodes']}
grid = Grid()
coords = {n: np.array(grid.project(item['lon'], item['lat'])) for n, item in nodes.items()}

cache = Path('.cache/worldblox/survey')
raster = np.load(cache / 'derived/24e46ae809798600/CA_AlamedaCo_3_2021/raster.npz')
ground = raster['ground']
edges = json.loads(Path('build/wall-observability/edges.json').read_text())['features']
data = {'assembled_origin_east_up_south_m': origin.tolist(), 'meters_per_stud':conversion['metersPerStud'],
        'nodes_east_south_m': {n:p.tolist() for n,p in coords.items()},
        'native': {key: {'node':entries[key]['node'], 'faces':len(v), 'aabb_absolute_m': [v.min(axis=(0,1)).tolist(), v.max(axis=(0,1)).tolist()]} for key,v in native.items()},
        'edges': {}, 'raw_osm_segments': []}

wall = native['mesh_02971']
for i, (first, last) in enumerate(zip(way['nodes'], way['nodes'][1:])):
    start, end = coords[first], coords[last]
    length = np.linalg.norm(end-start)
    axis = (end-start)/length
    outward = np.array([axis[1], -axis[0]])
    # Orient the normal away from the footprint.
    if np.dot(np.mean(list(coords.values()), axis=0)-start, outward) > 0:
        outward = -outward
    v = wall[:, :, [0, 2]]-start
    along, depth = v @ axis, v @ outward
    hits = (abs(depth).max(axis=1)<0.02) & (along.mean(axis=1)>0) & (along.mean(axis=1)<length)
    near = [start + u*axis + 2*outward for u in np.arange(0.5,length,1)]
    heights = [float(ground[int(p[1])+HALO,int(p[0])+HALO]) for p in near]
    data['raw_osm_segments'].append(dict(start_node=first,end_node=last,start_east_south_m=start.tolist(),length_m=length,
        axis_east_south=axis.tolist(),outward_east_south=outward.tolist(),
        native_coplanar_faces=int(hits.sum()),native_first_face_indices=np.flatnonzero(hits)[:12].tolist(),
        survey_ground_samples_m=[round(y,3) if np.isfinite(y) else None for y in heights]))
with np.load('build/wall-observability/primary_lidar.npz') as survey:
    for key, e in edges.items():
        if e['feature'] != 'w24025037':
            continue
        pts = survey[key]
        data['edges'][key] = dict(edge=e, point_columns='along, outward, absolute elevation, remaining fields raw',
                                  point_count=len(pts),
                                  point_column_ranges=np.round(np.stack((pts.min(axis=0),pts.max(axis=0))),3).tolist() if len(pts) else [],
                                  low_wall_returns_within_025m=int(((abs(pts[:,1])<=.25)&(pts[:,2]>100)&(pts[:,2]<105)).sum()))
east_wall = data['raw_osm_segments'][-4:]
data['east_wall_offset_survey'] = {}
for offset in (2, 4, 6):
    locations = [
        np.array(segment['start_east_south_m']) + u*np.array(segment['axis_east_south'])
        + offset*np.array(segment['outward_east_south'])
        for segment in east_wall for u in np.arange(.5, segment['length_m'], 1)
    ]
    ground_heights = [ground[int(z)+HALO, int(x)+HALO] for x,z in locations]
    surface_heights = [raster['surface'][int(z)+HALO, int(x)+HALO] for x,z in locations]
    data['east_wall_offset_survey'][offset] = dict(
        attempted=len(locations), ground_finite=int(np.isfinite(ground_heights).sum()),
        surface_finite=int(np.isfinite(surface_heights).sum()),
        surface_p10_p50_p90_m=np.round(np.nanpercentile(surface_heights, [10, 50, 90]), 3).tolist())
assert sum(s['native_coplanar_faces'] for s in east_wall) == 10
(HERE/'native-survey-check.json').write_text(json.dumps(data,indent=2)+'\n')

with Image.open(cache/'raw/naip-2022/24e46ae809798600/rgba-nir.tif') as aerial:
    step, tie = aerial.tag_v2[33550], aerial.tag_v2[33922]
    west, north = grid.project(tie[3],tie[4])
    east, south = grid.project(tie[3]+step[0]*aerial.width, tie[4]-step[1]*aerial.height)
    xmin,zmin,xmax,zmax = 911,267,973,344
    col = lambda x: (x-west)*aerial.width/(east-west)
    row = lambda z: (z-north)*aerial.height/(south-north)
    crop = aerial.crop((col(xmin),row(zmin),col(xmax),row(zmax))).convert('RGB')
scale = 10
crop = crop.resize(((xmax-xmin)*scale,(zmax-zmin)*scale),Image.Resampling.NEAREST)
draw = ImageDraw.Draw(crop)
xy = lambda p: ((p[0]-xmin)*scale,(p[1]-zmin)*scale)
draw.line([xy(coords[n]) for n in way['nodes']],fill='yellow',width=2)
for key,e in edges.items():
    if e['feature'] == 'w24025037':
        start = np.array(e['start'])
        end = start + np.array(e['axis'])*e['length_m']
        draw.line([xy(start),xy(end)],fill='cyan',width=2)
        draw.text(xy((start+end)/2+3*np.array(e['outward'])),key[-2:],fill='cyan')
for n,p in coords.items():
    draw.text(xy(p),str(n),fill='white')
crop.save(HERE/'naip-osm-check.png')
