"""Replay the surveyed RSF cut on the P516 collision proxy, selecting one native blob."""
import base64
from hashlib import sha256
import json
import mmap
from pathlib import Path
import re
import sys

import numpy as np
import trimesh

sys.path[:0] = [
    'research/berkeley/accuracy-pilot',
    'research/transfer/mapped-colonnades',
    "research/transfer/return-roofs",
]
from benchmark_native import geometry_columns
from colonnade import carve
from worldblox.experiment import mesh_heights

OUT = Path(__file__).resolve().parent
ROOT = Path('build/berkeley-native-p516')
FEATURE = 'w24025442'
NODE = 'Collision-r05_c02_w24025442_0_0_0_building'


def read(path):
    return json.loads(Path(path).read_text())


def packed_positions(place, entry):
    header = b'<Properties><string name="Name">' + entry['key'].encode() + b'</string></Properties>'
    pattern = re.compile(rb'<Item class="StringValue"><Properties><string name="Name">\d+</string><string name="Value">([^<]+)</string></Properties></Item>')
    with place.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = data.find(header)
        if start < 0:
            raise ValueError(f"Missing native mesh {entry['key']}")
        start += len(header)
        chunks = []
        while match := pattern.match(data, start):
            chunks.append(match[1])
            start = match.end()
    blob = base64.b64decode(b''.join(chunks), validate=True)
    return geometry_columns(entry, blob)[0], sha256(blob).hexdigest()


def main():
    manifest = read(ROOT / 'Rebuilt/geometry/manifest.json')
    place = next(ROOT.glob('Roblox Studio/**/*.rbxlx'))
    conversion = read(place.with_name('conversion.json'))
    entry, = [m for m in conversion['meshes'] if m['node'] == NODE]
    position, packed_hash = packed_positions(place, entry)
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scale = conversion['metersPerStud']
    absolute_center = origin + np.array(entry['center']) * scale
    vertices = (position.astype(float) * scale + absolute_center).reshape(-1, 3)
    before = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3))
    assert before.is_volume, 'Source proxy must be closed'
    profile_path = Path('build/berkeley-gallery-floor/manifest.json')
    feature = next(f for f in read(profile_path)['features'] if f['id'] == FEATURE)
    profile = feature['pieces'][0]['mapped_colonnade']
    changed = carve(before, profile)
    target = OUT / 'rsf-gallery-collision.glb'
    changed.visual = trimesh.visual.ColorVisuals(mesh=changed)
    changed.apply_translation(-absolute_center)
    changed.export(target)
    after = trimesh.load_mesh(target, process=True)
    after.apply_translation(absolute_center)
    assert after.is_volume
    stations = np.arange(.25, profile['length_m']-.25, .5)
    basis = np.array(profile['basis'])
    start = np.array(profile['start'])
    xy = start + stations[:, None] * basis[:, 0]
    floors = np.interp(stations, *np.array(profile['floor_sections']).T)
    body = np.column_stack((np.repeat(xy[:, 0], 3), (floors[:, None] + [.3, 1., 1.65]).ravel(), np.repeat(xy[:, 1], 3)))
    occupied = [int(mesh.contains(body).sum()) for mesh in (before, after)]
    heights = [mesh_heights(mesh, xy) for mesh in (before, after)]
    assert all(np.isfinite(h).all() for h in heights)
    roof_delta = float(np.max(np.abs(heights[0] - heights[1])))
    assert occupied == [len(body), 0] and roof_delta < .002
    evidence = {
        'feature_id': FEATURE, 'tile_id': feature['owner'], 'way_id': profile['way'],
        'replacement_node': NODE, 'source_native_mesh_key': entry['key'],
        'source_native_mesh_sha256': packed_hash,
        'profile_manifest': str(profile_path),
        'profile_manifest_sha256': sha256(profile_path.read_bytes()).hexdigest(),
        'profile': profile,
        'artifact': target.name, 'artifact_sha256': sha256(target.read_bytes()).hexdigest(),
        'artifact_transform': {
            'axes': ['east', 'up', 'south'], 'units': 'metres', 'rotation': 'identity',
            'translation_to_grid_metres': absolute_center.tolist(),
            'translation_to_assembled_metres': (absolute_center - origin).tolist(),
            'native_center_studs': entry['center'], 'metres_per_stud': scale,
            'tile_local_translation_metres': (absolute_center - (origin + np.array(next(t for t in manifest['tiles'] if t['id'] == feature['owner'])['translation_in_assembled_m']))).tolist(),
        },
        'probes': {'stations': len(stations), 'body_probes': len(body), 'occupied_before_after': occupied,
                   'roof_probes': len(xy), 'max_roof_delta_m': roof_delta},
        'faces_before_after': [len(before.faces), len(after.faces)],
    }
    (OUT / 'rsf-gallery-collision.json').write_text(json.dumps(evidence, indent=2) + '\n')


if __name__ == '__main__':
    main()
