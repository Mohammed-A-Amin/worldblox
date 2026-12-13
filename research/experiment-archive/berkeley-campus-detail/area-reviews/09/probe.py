"""Replay area 09 from the native place, decoding only assigned tile meshes."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import LineString, Point

from benchmark_native import geometry_columns, virtual_blobs
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parent.parent
NATIVE = Path('build/berkeley-native-p516')
MAP = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
ASSIGNMENT = next(a for a in json.loads((OUT.parent/'assignments.json').read_text()) if a['id']=='09')
TILES = ASSIGNMENT['tiles']


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as data:
        h = sha256()
        for block in iter(lambda: data.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def native_triangles(place, entries, origin, scale):
    """Keep each Geometry child until its key can be tested, then discard it."""
    by_key = {item['key']:item for item in entries}
    stack = []
    result = defaultdict(list)
    for event, item in ET.iterparse(place, events=('start','end')):
        if item.tag != 'Item':
            continue
        if event == 'start':
            stack.append(item)
            continue
        stack.pop()
        name = item.findtext('Properties/string[@name="Name"]')
        parent = stack[-1] if stack else None
        if name in by_key:
            entry = by_key[name]
            container = ET.Element('Selected')
            container.append(item)
            blob = virtual_blobs(container)[name]
            positions = geometry_columns(entry, blob)[0]
            category = entry['node'].split('_',2)[2]
            category = re.sub(r'_\d+$', '', category)
            triangles = (positions.astype(float)+entry['center'])*scale+origin
            result[entry['node'][:7],category].append(triangles)
        if parent is not None and not (name or '').startswith('chunk_'):
            if not (parent.findtext('Properties/string[@name="Name"]') in by_key):
                parent.remove(item)
    assert sum(map(len,result.values())) == len(entries)
    return {key:np.concatenate(items) for key,items in result.items()}


def heights(tri, points):
    """Top triangle intersection at each east/south point, in absolute meters."""
    values = []
    xz = tri[:, :, [0,2]]
    a = xz[:,1]-xz[:,0]
    b = xz[:,2]-xz[:,0]
    det = a[:,0]*b[:,1]-a[:,1]*b[:,0]
    valid = np.abs(det)>1e-10
    xz, a, b, det, tri = xz[valid], a[valid], b[valid], det[valid], tri[valid]
    lo, hi = xz.min(axis=1)-1e-6, xz.max(axis=1)+1e-6
    for point in points:
        mask = ((lo <= point) & (point <= hi)).all(axis=1)
        dx, dz = (point-xz[mask,0]).T
        u = (dx*b[mask,1]-dz*b[mask,0])/det[mask]
        v = (a[mask,0]*dz-a[mask,1]*dx)/det[mask]
        hit = (u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)
        yy = tri[mask,:,1]
        y = yy[:,0]+u*(yy[:,1]-yy[:,0])+v*(yy[:,2]-yy[:,0])
        values.append(float(y[hit].max()) if hit.any() else None)
    return values


def stair_trial(raw, points, approach_nodes, pavement, ground, width):
    """Fit metric treads between the two rendered approaches and score a local cut."""
    start, end = np.array([points[node] for node in raw['nodes']])
    length = np.linalg.norm(end-start)
    along = (end-start)/length
    across = np.array([-along[1], along[0]])
    count = int(raw['tags']['step_count'])
    landing_xz = []
    for end_xz, next_node in zip((start,end), approach_nodes):
        toward = points[next_node]-end_xz
        landing_xz.append(end_xz+.35*toward/np.linalg.norm(toward))
    landing_xz = np.array(landing_xz)
    landing_y = np.array(heights(pavement,landing_xz))
    levels = np.linspace(*landing_y,count)
    boundaries = np.linspace(0,length,count+1)
    polygons = []
    for i in range(count):
        corners = [(start+station*along+offset*across).tolist()
                   for station,offset in [(boundaries[i],-width/2),(boundaries[i+1],-width/2),
                                          (boundaries[i+1],width/2),(boundaries[i],width/2)]]
        polygons.append(dict(corners_xz_m=corners,tread_y_m=float(levels[i])))
    samples = [(i,start+(boundaries[i]+f*length/count)*along+offset*across)
               for i in range(count) for f in (.1,.4,.6,.9)
               for offset in width*np.array([-.44,-.28,0,.28,.44])]
    xz = [xy for _,xy in samples]
    terrain_y = np.array(heights(ground,xz))
    prior_y = np.array(heights(pavement,xz),dtype=float)
    tread_y = np.array([levels[i] for i,_ in samples])
    desired_ground = np.minimum(terrain_y,tread_y-.02)
    cut = terrain_y-desired_ground
    assert np.all(np.diff(levels)<0) and np.max(abs(np.diff(levels)))<.218
    assert max(cut)<.8
    assert min(tread_y-desired_ground)>=.01999
    return dict(id='w'+str(raw['id']), tile='r02_c01', node_ids=raw['nodes'],
                frame='absolute east/up/south meters', start_xz_m=start.tolist(),
                along_xz=along.tolist(), across_xz=across.tolist(), length_m=float(length),
                width_m=width, width_basis='Existing generator default for untagged stair width',
                material=raw['tags']['surface'], handrail=raw['tags']['handrail'],
                landing_control_xz_m=landing_xz.tolist(), landing_control_y_m=landing_y.tolist(),
                tread_count=count, modeled_internal_riser_m=float(abs(levels[1]-levels[0])),
                local_terrain_cut_rule='Inside each tread footprint only, cap terrain at tread y minus 0.02 m. Parent must resolve shoulders, approaches, and rail anchoring.',
                treads=polygons, evaluated_probes=len(samples),
                baseline_buried_over_3cm=int(np.sum(prior_y<terrain_y-.03)),
                baseline_pavement_misses=int(np.count_nonzero(~np.isfinite(prior_y))),
                baseline_lowest_clearance_m=float(np.nanmin(prior_y-terrain_y)),
                trial_buried_over_3cm=int(np.sum(tread_y<desired_ground-.03)),
                minimum_trial_clearance_m=float(min(tread_y-desired_ground)),
                cut_required_at_probes=int(np.sum(cut>0)), deepest_trial_cut_m=float(max(cut)),
                maximum_trial_support_height_m=float(max(tread_y-desired_ground)),
                verification_scope='Analytical comparison at fixed stations using reopened native payload. Planned cut evaluated pointwise. Parent export and physical riser/width measurement are pending.')



def main():
    place = next(NATIVE.glob('Roblox Studio/**/*.rbxlx'))
    conversion = read(place.with_name('conversion.json'))
    manifest = read(NATIVE/'Rebuilt/geometry/manifest.json')
    grid = Grid(manifest['bounds_wsen'])
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scale = manifest['meters_per_stud']
    selected = [r for r in conversion['meshes'] if r['node'][:7] in TILES]
    triangles = native_triangles(place, selected, origin, scale)
    assert len(selected)==sum(1 for r in selected if not r.get('collisionProxy'))
    elements = read(MAP)['elements']
    nodes = {r['id']:r for r in elements if r['type']=='node'}
    points = {key:grid.project(r['lon'],r['lat']) for key,r in nodes.items()}
    ways = {r['id']:r for r in elements if r['type']=='way'}
    result = {'native_place_sha256':digest(place), 'osm_snapshot_sha256':digest(MAP),
              'assembled_origin_east_up_south_m':origin.tolist(), 'meters_per_stud':scale, 'tiles':{}}
    for tile in (t for t in grid.tiles() if t.key in TILES):
        geom = {k:v for (t,k),v in triangles.items() if t==tile.key}
        surface = np.concatenate([v for k,v in geom.items() if k in {'asphalt','concrete','pavers','gravel','wood','metal'}])
        if tile.key == 'r02_c01':
            from worldblox.mapdata import ROAD_WIDTH
            trial = stair_trial(ways[407995245],points,(4100150269,4100150253),geom['concrete'],geom['ground'],ROAD_WIDTH['steps'])
            trial.update(native_place_sha256=result['native_place_sha256'],
                         osm_snapshot_sha256=result['osm_snapshot_sha256'],
                         tile_translation_in_assembled_m=next(t['translation_in_assembled_m'] for t in manifest['tiles'] if t['id']==tile.key),
                         assembled_origin_east_up_south_m=origin.tolist(), meters_per_stud=scale,
                         sources=['https://www.openstreetmap.org/way/407995245',
                                  'https://www.tgp-inc.com/project/li-ka-shing-center/'])
            (OUT/'w407995245-stair-trial.json').write_text(json.dumps(trial,indent=2)+'\n')
        counts = Counter()
        routes = []
        for raw in ways.values():
            tags = raw.get('tags',{})
            if tags.get('highway') not in {'footway','path','steps','pedestrian','cycleway'}:
                continue
            if len(raw['nodes'])<2 or any(n not in points for n in raw['nodes']):
                continue
            line = LineString([points[n] for n in raw['nodes']])
            if not line.intersects(tile.polygon):
                continue
            kind = tags['highway']
            counts[kind]+=1
            locations = [line.interpolate(f,normalized=True) for f in np.arange(.025,1,.05)]
            xy = np.array([p.coords[0] for p in locations if tile.polygon.covers(p)])
            if not len(xy):
                continue
            top = heights(surface,xy)
            ground = heights(geom['ground'],xy)
            deltas = [None if a is None or b is None else round(a-b,4) for a,b in zip(top,ground)]
            routes.append(dict(id='w'+str(raw['id']), kind=kind, tags=tags, length_m=line.length,
                               xz=xy.tolist(), pavement_m=top, terrain_m=ground, pavement_minus_terrain_m=deltas))
        entrance_ids = [
            key for key,r in nodes.items() if r.get('tags',{}).get('entrance') and tile.polygon.covers(Point(points[key]))
        ]
        canopy = [points[key] for key,r in nodes.items() if r.get('tags',{}).get('natural')=='tree'
                  and tile.polygon.covers(Point(points[key]))]
        crowns = heights(geom['foliage'], canopy)
        result['tiles'][tile.key] = dict(bounds_east_south_m=tile.bounds, route_counts=counts,
           entrance_nodes=entrance_ids, mapped_tree_centers=len(canopy),
           mapped_tree_center_crown_hits=sum(y is not None for y in crowns),
           triangle_counts={k:len(v) for k,v in geom.items()},
           building_mesh_bounds_abs_m={k:[v.min(axis=(0,1)).tolist(),v.max(axis=(0,1)).tolist()]
                                       for k,v in geom.items() if re.match(r'w\d+', k)},
           terrain_height_range_m=[geom['ground'][:,:,1].min(),geom['ground'][:,:,1].max()], routes=routes)
    (OUT/'native-probes.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
