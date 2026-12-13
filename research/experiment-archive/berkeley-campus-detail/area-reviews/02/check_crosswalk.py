"""Recheck historic survey outlines against selected native mesh payloads."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
import trimesh

from benchmark_native import geometry_columns
from worldblox.experiment import mesh_heights

OUT = Path(__file__).resolve().parent
SOURCE = Path('research/transfer/north-wall/survey-crosswalk.json')
TILE = 'r00_c04'
LAYERS = ('asphalt', 'concrete', 'pavers', 'paint', 'ground')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def selected_payloads(place, keys):
    """Stream XML while retaining Value strings from selected Geometry blobs only."""
    stack = []
    payloads = {}
    for event, item in ET.iterparse(place, events=('start', 'end')):
        if event == 'start':
            stack.append([item, None, []])
            continue
        record = stack.pop()
        if item.tag == 'string' and len(stack) >= 2:
            owner = stack[-2]
            if item.get('name') == 'Name':
                owner[1] = item.text
            elif item.get('name') == 'Value' and len(stack) >= 4:
                if stack[-3][1] in keys and stack[-4][1] == 'Geometry':
                    owner[2].append(item.text)
        if item.tag == 'Item' and len(stack) >= 2:
            parent = stack[-1]
            if parent[1] in keys and stack[-2][1] == 'Geometry':
                parent[2].append((record[1], record[2][0]))
            elif parent[1] == 'Geometry' and record[1] in keys:
                payloads[record[1]] = base64.b64decode(
                    ''.join(value for _, value in sorted(record[2])), validate=True
                )
        if stack:
            stack[-1][0].remove(item)
    assert payloads.keys() == keys
    return payloads


def paint_solid(corners, road_at_corners):
    """Build a closed plate from the four survey corners in boundary order."""
    top = np.column_stack((corners[:, 0], road_at_corners + .014, corners[:, 1]))
    vertices = np.vstack((top, top - [0, .008, 0]))
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(((j, i, i + 4), (j, i + 4, j + 4)))
    result = trimesh.Trimesh(vertices, faces, process=False)
    result.fix_normals()
    assert result.is_volume
    return result


def run(folder, output_name):
    place, = folder.glob('Roblox Studio/**/*.rbxlx')
    conversion = read(place.parent / 'conversion.json')
    manifest = read(folder / 'Rebuilt/geometry/manifest.json')
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    tile = next(tile for tile in manifest['tiles'] if tile['id'] == TILE)
    scale = conversion['metersPerStud']
    entries = {entry['key']: (layer, entry)
               for entry in conversion['meshes'] if not entry.get('collisionProxy')
               for layer in LAYERS if entry['node'].startswith(f'{TILE}_{layer}')}
    payloads = selected_payloads(place, entries.keys())
    meshes = {layer: [] for layer in LAYERS}
    for key, (layer, entry) in entries.items():
        pos = geometry_columns(entry, payloads[key])[0].reshape(-1, 3).astype(float)
        pos = (pos + entry['center']) * scale + origin
        meshes[layer].append(trimesh.Trimesh(pos, np.arange(len(pos)).reshape(-1, 3), process=False))

    def surface(points, layer):
        result = np.full(len(points), np.nan)
        for mesh in meshes[layer]:
            result = np.fmax(result, mesh_heights(mesh, points))
        return result

    paint_footprint = unary_union([
        triangle for mesh in meshes['paint']
        for face in mesh.triangles
        if (triangle := Polygon(face[:, [0, 2]])).area > 1e-10
    ])
    records = read(SOURCE)
    results, additions = [], []
    terrain_layers = ('ground', 'concrete', 'pavers')
    for index, record in enumerate(records):
        corners = np.array(record['outline'])
        xy = np.array(record['center']) + np.linspace(0, 1, 7)[:, None, None] * (
            np.concatenate((corners, (corners + np.roll(corners, 1, axis=0)) / 2))
            - record['center'])
        probes = np.unique(xy.reshape(-1, 2), axis=0)
        road = surface(probes, 'asphalt')
        paint = surface(probes, 'paint')
        other = np.fmax.reduce([surface(probes, layer) for layer in terrain_layers])
        overlap_m2 = paint_footprint.intersection(Polygon(corners)).area
        state = 'candidate'
        if np.isfinite(paint).any() or overlap_m2 > 1e-8:
            state = 'existing paint'
        elif not np.isfinite(road).all():
            state = 'incomplete asphalt'
        elif np.any(other > road + .025):
            state = 'other surface above asphalt'
        results.append({
            'outline_index': index, 'state': state, 'probe_count': len(probes),
            'asphalt_hits': int(np.isfinite(road).sum()),
            'paint_hits': int(np.isfinite(paint).sum()),
            'existing_paint_overlap_m2': overlap_m2,
            'other_surface_above_asphalt_hits': int((other > road + .025).sum()),
        })
        if state == 'candidate':
            mesh = paint_solid(corners, surface(corners, 'asphalt'))
            additions.append((index, mesh, probes, road))
    patch_path = OUT / f'{output_name}-crosswalk.glb'
    if additions:
        scene = trimesh.Scene()
        for index, mesh, _, _ in additions:
            mesh.apply_translation(-origin)
            mesh.visual.vertex_colors = [225, 224, 209, 255]
            name = f'{TILE}_survey_crosswalk_{index:02}'
            scene.add_geometry(mesh, node_name=name, geom_name=name)
        scene.export(patch_path)
        reopened = trimesh.load_scene(patch_path, process=False)
        for index, _, probes, road in additions:
            name = f'{TILE}_survey_crosswalk_{index:02}'
            test_mesh = reopened.geometry[name]
            test_mesh.merge_vertices(merge_norm=True)
            assert test_mesh.is_volume
            pad = np.asarray(records[index]['center'])
            interior = pad + .999 * (probes - pad)
            tops = mesh_heights(test_mesh, interior - origin[[0, 2]]) + origin[1]
            clearance = tops - surface(interior, 'asphalt')
            assert np.isfinite(clearance).all()
            assert .003 < clearance.min() <= clearance.max() < .04
            results[index]['reopened_clearance_m'] = [float(clearance.min()), float(clearance.max())]
    report = {
        'place': str(place), 'place_sha256': digest(place), 'source': str(SOURCE),
        'source_sha256': digest(SOURCE), 'tile': TILE,
        'decoded_mesh_chunks_by_layer': {k: len(v) for k, v in meshes.items()},
        'artifact': str(patch_path.relative_to(Path.cwd())) if additions else None,
        'artifact_sha256': digest(patch_path) if additions else None,
        'transform': {'axes': 'east, up, south', 'units': 'meters',
                      'add_for_absolute_metric_xyz': origin.tolist(),
                      'add_for_tile_local_xyz': (-np.array(tile['translation_in_assembled_m'])).tolist()},
        'checks': results,
    }
    (OUT / f'{output_name}-crosswalk-check.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2])
