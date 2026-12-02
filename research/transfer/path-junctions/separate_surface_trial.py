"""Diagnose coincident paving in a frozen export by separating one surface locally."""
from pathlib import Path
import json
import sys

import numpy as np
import trimesh
from worldblox.export import write_json
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[1]/'walking-facades'))
from path_span_transfer import rewrite


def run(base, out, node, joint):
    manifest = json.loads((base/'manifest.json').read_text())
    tile, = [t for t in manifest['tiles'] if node.startswith(t['id']+'_')]
    scene = trimesh.load_scene(base/tile['glb'], process=False)
    transform, key = scene.graph[node]
    assert np.allclose(transform[:3,:3], np.eye(3))
    original = scene.geometry[key].vertices
    offset = np.array(manifest['assembled_origin_east_up_south_m']) + tile['translation_in_assembled_m'] + transform[:3,3]
    distance = np.linalg.norm(original[:,[0,2]] + offset[[0,2]] - joint, axis=1)
    changed = original.copy()
    changed[:,1] += .001 * np.clip((10-distance)/3, 0, 1)
    assert np.any(changed != original)
    out.mkdir()
    (out/'tiles').mkdir()
    for name in ('quality.json','terrain','scale-28m.glb','place_tiles.luau','cameras.json'):
        (out/name).symlink_to((base/name).resolve())
    for t in manifest['tiles']:
        if t != tile:
            (out/t['glb']).symlink_to((base/t['glb']).resolve())
    for path, record, field in [(tile['glb'],tile,'sha256'),('campus.glb',manifest,'assembly_sha256')]:
        record[field] = rewrite(base/path, out/path, {node:changed})
    manifest['assembly_bytes'] = (out/'campus.glb').stat().st_size
    sources = json.loads((base/'sources.json').read_text())
    sources['paving_depth_diagnostic'] = dict(node=node,joint=list(joint),maximum_raise_m=.001)
    write_json(out/'sources.json', sources)
    write_json(out/'manifest.json', manifest)
    verify(out)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], np.array(sys.argv[4:6],dtype=float))
