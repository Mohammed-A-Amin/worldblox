"""Append the entrance sign to the verified Magnes façade without repacking the campus."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.affinity import affine_transform
from shapely.geometry import box
from shapely.ops import unary_union
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, field, folder_body, group_bytes, index_layout, layout,
    once, open_mapping, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parents[1]
ROOT = DETAIL.parents[1]
BASE = DETAIL / 'ground-photo-campus-v16-verified'
DRIVE = ROOT / 'build/magnes-drive'
EDGE_FILE = ROOT / 'build/wall-observability/edges.json'
FEATURE = 'w37060579'
EDGE = FEATURE + '-e0003'
HOST = 'r04_c00_w37060579_0_0_0_building'
DOOR = 'r04_c00_w37060579_0_1_0_mapped_doors'
NODE = HOST + '-allston-entrance-raised-lettering'
RECIPE = '132-magnes-allston-raised-lettering'
SCALE = .28
WIDTH, LETTER_HEIGHT = 6.25, .61
BACK, FACE = -.030, .084
SIGN = 'THE MAGNES'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def native_columns(mapping, entry):
    parent = ET.Element('Geometry')
    parent.append(ET.fromstring(group_bytes(mapping, 'Geometry', entry['key'])))
    return geometry_columns(entry, virtual_blobs(parent)[entry['key']])


def coordinates(mapping, row, origin):
    return (native_columns(mapping, row)[0] + row['center']) * SCALE + origin


def glyph_polygons():
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 196)
    image = Image.new('L', (1750, 270))
    draw = ImageDraw.Draw(image)
    x = 8.
    for char in SIGN:
        draw.text((round(x), 8), char, font=font, fill=255)
        x += font.getlength(char) + 18
    rows = np.asarray(image) > 127
    spans = []
    for y, row in enumerate(rows):
        ends = np.flatnonzero(np.diff(np.r_[False,row,False]))
        spans.extend(box(a,y,b,y+1) for a,b in ends.reshape(-1,2))
    outline = unary_union(spans).simplify(.8, preserve_topology=True)
    left, bottom, right, top = outline.bounds
    sx, sy = WIDTH/(right-left), LETTER_HEIGHT/(top-bottom)
    glyphs = [affine_transform(glyph,(sx,0,0,-sy,-left*sx,top*sy))
              for glyph in outline.geoms]
    assert len(glyphs) == len(SIGN.replace(' ', '')) and all(p.is_valid for p in glyphs)
    return sorted(glyphs, key=lambda p: p.bounds[0])


def make_sign(station, low, start, axis, outward, origin):
    pieces = []
    samples = []
    for glyph in glyph_polygons():
        p = glyph.representative_point()
        samples.append((station-p.x, low+p.y))
        letter = trimesh.creation.extrude_polygon(glyph, FACE-BACK, engine='earcut')
        verts = letter.vertices.copy()
        horizontal = start + (station-verts[:,0,None])*axis + (verts[:,2,None]+BACK)*outward
        letter.vertices = np.column_stack((horizontal[:,0], low+verts[:,1], horizontal[:,1])) - origin
        if np.linalg.det(np.column_stack((-axis, outward))) < 0:
            letter.invert()
        assert letter.is_watertight and letter.is_winding_consistent and letter.volume > 0
        # The official close-up shows charcoal/silver faces and a warmer edge in the reveal.
        colors = np.tile([57, 54, 49, 255], (len(letter.faces), 1))
        faces_out = letter.face_normals[:, [0,2]] @ outward
        colors[faces_out > .9] = [96, 97, 91, 255]
        # Encode hard color boundaries without sharing vertices across faces.
        mesh = trimesh.Trimesh(vertices=letter.triangles.reshape(-1,3),
                               faces=np.arange(3*len(letter.faces)).reshape(-1,3), process=False)
        mesh.visual.vertex_colors = np.repeat(colors, 3, axis=0)
        pieces.append(mesh)
    return trimesh.util.concatenate(pieces), np.asarray(samples)


def verify_contact(surface, samples, start, axis, outward, label):
    triangles = trimesh.Trimesh(vertices=surface.reshape(-1,3),
                               faces=np.arange(surface.size//3).reshape(-1,3), process=False)
    horizontal = start + samples[:,0,None]*axis + .25*outward
    rays = np.column_stack((horizontal[:,0], samples[:,1], horizontal[:,1]))
    hits, ids, _ = triangles.ray.intersects_location(rays, np.tile([-outward[0],0,-outward[1]],
                                              (len(rays),1)), multiple_hits=False)
    depths = (hits[:,[0,2]]-start) @ outward
    if len(set(ids)) != len(rays) or not np.all((BACK < depths) & (depths < FACE)):
        raise ValueError(f'{label} does not intersect every letter: {ids.tolist()}, {depths.tolist()}')
    return {'glyphs_contacting':len(ids), 'surface_depth_m': [float(depths.min()),float(depths.max())],
            'minimum_back_penetration_m':float(depths.min()-BACK)}


def check_module_clearance(base, meta, placements, origin, start, axis, outward, station, low):
    relevant = [row for _, row in placements.values() if row.get('feature') == FEATURE]
    kit_names = {'Kit-'+row['kit'] for row in relevant}
    kits = {row['node'][4:]:coordinates(base, row, np.zeros(3))
            for row in meta['meshes'] if row['node'] in kit_names}
    assert {'Kit-'+name for name in kits} == kit_names
    gaps = {}
    for row in relevant:
        scale = [row.get(key, 1.) for key in ('widthScale','heightScale','depthScale')]
        x,y,z = (kits[row['kit']]*scale).transpose(2,0,1)
        dx,dz = row['along']
        world = np.stack((dx*x-dz*z,y,dz*x+dx*z),axis=-1) + origin + row['xyz']
        horizontal = world[:,:,[0,2]]-start
        stations, depths, heights = horizontal@axis, horizontal@outward, world[:,:,1]
        if (stations.min() > station or stations.max() < station-WIDTH
                or depths.min() > FACE or depths.max() < BACK):
            continue
        gap = max(low-float(heights.max()), float(heights.min())-low-LETTER_HEIGHT)
        if gap <= 0:
            raise ValueError(f'Entrance lettering overlaps façade module {row["id"]}')
        gaps[row['id']] = gap
    assert gaps
    return gaps


def evidence(station):
    frame_ids = {'513464625','513464705'}
    archive = ROOT / 'research/berkeley/kartaview-camera-metadata.json.gz'
    with gzip.open(archive) as stream:
        catalog = json.load(stream)
    dates = {row[0]: row[catalog['columns'].index('shotDate')] for row in catalog['rows'] if row[0] in frame_ids}
    assert dates.keys() == frame_ids
    photos = [row for row in read(DRIVE/'receipts.json') if row['id'] in frame_ids]
    for row in photos:
        photo = DRIVE / 'images' / row['file']
        assert digest(photo) == row['sha256']
        row.update(local=str(photo), archived_capture_time=dates[row['id']])
    lidar = []
    for file in sorted(DRIVE.glob('*-wall.npz')):
        with np.load(file) as cloud:
            band = (cloud['station'] >= station-WIDTH) & (cloud['station'] <= station)
            face_band = band & (cloud['z'] >= 61.9) & (cloud['z'] <= 62.8)
            near_plane = face_band & (abs(cloud['depth']) <= .20)
            lidar.append({'path':str(file), 'sha256':digest(file), 'all_height_returns_in_span':int(band.sum()),
                          'returns_in_sign_height_band':int(face_band.sum()),
                          'height_band_returns_within_20_cm_of_wall':int(near_plane.sum())})
    official = DETAIL / 'photo-reference/8eee834de694c546.jpg'
    return {'street_photos':photos, 'capture_metadata':str(archive),
            'university_closeup':{'path':str(official),'sha256':digest(official),
              'url':'https://www.berkeley.edu/wp-content/uploads/2020/07/Magnes.jpg'},
            'lidar_wall_crops':lidar,'wall_edge':f'{EDGE_FILE}#{EDGE}',
            'cached_osm':str(ROOT/'.cache/osm'),
            'door_sill_survey':str(ROOT/'research/transfer/entrance-relief/doorway-returns.json')}


def check_bytes(base, candidate, edits):
    old = new = 0
    for a,b,payload in [*sorted(edits), (len(base),len(base),b'')]:
        for offset in range(0, a-old, 4<<20):
            width = min(4<<20, a-old-offset)
            assert base[old+offset:old+offset+width] == candidate[new+offset:new+offset+width]
        new += a-old
        assert candidate[new:new+len(payload)] == payload
        old, new = b, new+len(payload)
    assert new == len(candidate)


def build():
    base_path = once(BASE)
    candidate = OUT / 'Magnes Entrance Relief Candidate.rbxlx'
    origin = np.array(read(BASE/'Rebuilt/geometry/manifest.json')['assembled_origin_east_up_south_m'])
    edge = read(EDGE_FILE)['features'][EDGE]
    start, axis, outward = map(np.asarray,(edge['start'],edge['axis'],edge['outward']))
    with open_mapping(base_path) as base:
        a,b,original = field(base, 'manifest')
        assert original['metersPerStud'] == SCALE
        assert read(base_path.with_name('conversion.json')) == {'place':base_path.name,**original}
        rows = {row['node']:row for row in original['meshes'] if FEATURE in row['node']}
        door = coordinates(base, rows[DOOR], origin)
        door_station = (door[:,:,[0,2]]-start) @ axis
        western_door = door[door_station.min(axis=1) > 17]
        assert len(western_door) * 2 == len(door)
        western_station = (western_door[:,:,[0,2]]-start) @ axis
        center = float((western_station.min()+western_station.max())/2)
        top = float(western_door[:,:,1].max())
        # The sign reads eastward and extends farther east than west of the entrance.
        station, low = center+2.42, top+.82
        placements = index_layout(layout(base))
        gaps = check_module_clearance(base, original, placements, origin, start, axis,
                                      outward, station, low)
        sources = evidence(station)
        mesh, samples = make_sign(station, low, start, axis, outward, origin)
        visual, collision = HOST+'-wall-finish', 'Collision-'+HOST
        contact = {label:verify_contact(coordinates(base, rows[node], origin), samples, start, axis,
                                       outward, label)
                   for label,node in [('visual_wall',visual),('collision_wall',collision)]}
        meta = copy.deepcopy(original)
        arrays = ET.Element('Geometry')
        bounds, = pack_node(np.eye(4), mesh, {'vertex_colors':mesh.visual.vertex_colors},
                           np.zeros(3), SCALE, arrays, ET.Element('Images'), meta, NODE, None)
        assert np.all(bounds[0] >= meta['bounds'][0]) and np.all(bounds[1] <= meta['bounds'][1])
        entry = meta['meshes'][-1]
        assert not entry['maps'] and entry['key'] not in {r['key'] for r in original['meshes']}
        entry['walkable'] = False
        meta['triangles'] = sum(row['faces'] for row in meta['meshes'])
        pos = folder_body(base, 'Geometry')
        edits = [(a,b,serialized(meta)), (pos,pos,ET.tostring(arrays[0]))]
        write_with_edits(base, candidate, edits)
        try:
            with open_mapping(candidate) as reopened:
                check_bytes(base,reopened,edits)
                actual = field(reopened,'manifest')[2]
                assert actual == meta
                position, normals, uv, colors = native_columns(reopened,entry)
                error = float(np.max(abs((position+entry['center'])*SCALE-mesh.triangles)))
                assert error < .00001 and np.isfinite(normals).all()
                assert set(map(tuple,colors.reshape(-1,4))) == set(map(tuple,mesh.visual.vertex_colors))
                assert not scoped_ids(placements,reopened,None)
                spec = {'nodes':'^'+NODE+'$', 'key':RECIPE}
                modified, blocks, images, audit = additions(copy.deepcopy(original),original,actual,
                                                            base,base,reopened,spec)
                assert len(blocks) == len(audit) == 1 and not modified and not images
                assert audit[0]['faces_after'] == len(mesh.faces)
            # Stream XML over the file once to check the entire native document is well-formed.
            for _, element in ET.iterparse(candidate, events=('end',)):
                element.clear()
        except BaseException:
            candidate.unlink()
            raise

    base_hash, output_hash = digest(base_path), digest(candidate)
    receipt = {'status':'native_mesh_verified','feature_id':FEATURE,
               'baseline':str(base_path),'base_sha256':base_hash,
               'candidate_path':str(candidate),'candidate_sha256':output_hash,
               'changed_nodes':[{'node':NODE,'chunk':entry['chunk'],'action':'added','faces':len(mesh.faces)}],
               'recipe_keys':{'mesh_key':entry['key'],'detail_recipe_id':RECIPE,'changed_placement_ids':[]},
               'merge_spec':{**spec,'baseline':str(base_path),'patch':str(candidate),'patch_sha256':output_hash},
               'sources':sources,
               'detail':{'lettering':SIGN,'wall_station_m':[station-WIDTH,station],
                         'elevation_m':[low,low+LETTER_HEIGHT],'estimated_projection_m':FACE,
                         'western_mapped_door_station_m':center,'western_mapped_door_head_m':top,
                         'visual_material':'Charcoal metal vertex colors with separate edge and face tones'},
               'physical_attachment':{**contact,'visual_host_node':visual,'collision_host_node':collision,
                                      'walkable':False,'collision_proxy':False,'facade_module_vertical_clearance_m':gaps},
               'verification':{'offline_xml_reopened':True,'packed_vertices_reopened':True,
                               'max_vertex_readback_error_m':error,'unchanged_outside_manifest_and_mesh_insert':True,
                               'bounds_scale_and_placement_recipes_preserved':True,
                               'merge_checked_native_additions_accepted':True,'merge_transfer':audit,
                               'source_photos_embedded':False,'studio_run':False},
               'limitations':'Sign station uses the western mapped door and photo composition. Typeface, spacing, '
                             'size, depth and color are visual approximations. LiDAR does not resolve the letters '
                             'or the doorway recess. Existing entry geometry and collision were preserved.'}
    (OUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({'contact':contact,'verify':receipt['verification'],'sha256':output_hash},indent=2))


if __name__ == '__main__':
    build()
