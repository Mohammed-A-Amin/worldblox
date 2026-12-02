"""Read newly exposed doors, flanks and overhead surfaces from two regional assemblies."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def manifest(folder):
    return json.loads((folder / "manifest.json").read_bytes())


def reaches(mesh, start, direction):
    hits, _, _ = mesh.ray.intersects_location([start], [direction], multiple_hits=False)
    if not len(hits):
        raise ValueError("Expected a visible surface along the probe")
    return float((hits[0] - start) @ direction)


def grade(base, candidate):
    old, new = map(manifest, (base, candidate))
    origin = np.asarray(new['assembled_origin_east_up_south_m'])
    _, scenery, _ = load_map(Grid(new['bounds_wsen']), Path('.cache/osm'), path_entries=True)
    prior = {r['osm_node'] for f in old['features'] for p in f['pieces'] for r in p.get('mapped_doors', [])}
    views, rows = [], []
    scenes = [trimesh.load(folder/'campus.glb', process=False) for folder in (base, candidate)]
    names = [feature_nodes(scene, m['features'], None) for scene, m in zip(scenes, (old, new))]
    for f in new['features']:
        for piece in f['pieces']:
            for rec in piece.get('mapped_doors', []):
                node = rec['osm_node']
                if node in prior:
                    continue
                door = next(d for d in scenery.entrances[f['id']] if d.node == node)
                center = np.array([door.origin[0], rec['threshold_elevation_m'], door.origin[1]])
                outward = np.r_[door.normal[0], 0, door.normal[1]]
                along = np.r_[door.axis[0], 0, door.axis[1]]
                depths = []
                for scene, groups in zip(scenes, names):
                    mesh = _world_mesh(scene, groups[f['id']], origin)
                    targets = [center + along*x + [0, y, 0] for x, y in (
                        (0,1), (door.width/2+.035,1), (-door.width/2-.035,1),
                        (0,door.height+.035), (door.width/2+.2,1))]
                    depths.append([.5-reaches(mesh, t+.5*outward, -outward) for t in targets])
                roof = _world_mesh(scenes[1], [n for roof in door.overhead_roofs for n in names[1][roof]], origin)
                distances = [reaches(roof, center + outward*.13 + along*x, np.array([0,1.,0]))
                             for x in (-door.width/2, 0, door.width/2)]
                rows.append(dict(id=node, building=f['name'], before_depth_m=depths[0],
                                 after_depth_m=depths[1], roof_above_sill_m=distances))
                views.append(dict(eye=(center+outward*3.6+along*.65+[0,1.55,0]-origin).tolist(),
                                  target=(center+[0,1.25,0]-origin).tolist()))
    if not rows:
        raise ValueError("No additional door meshes")
    (candidate/'cameras.json').write_text(json.dumps(views, indent=2)+'\n')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','candidate','output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(grade(args.base, args.candidate), indent=2)+'\n')
