"""Reattach measured perimeter-walk trial meshes to the structured, textured export."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

from restore_surveyed_gallery import package_shell
from worldblox.campus_building_grade import _world_mesh


def package(base, trial, grade, output):
    records = json.loads(grade.read_bytes())
    if len(records) != 1:
        raise ValueError('This packager expects one reconstructed shell')
    way, row = next(iter(records.items()))
    manifest = json.loads((base / 'manifest.json').read_bytes())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scene = trimesh.load_scene(trial / 'campus.glb', process=False)
    shell = _world_mesh(scene, [row['feature'] + '_ring_trial'], origin)
    profile = dict(way=way, access_ways=row['access_ways'], openings=row['openings'],
                   estimated_clearance_m=row['applied_clearance_m'])
    if 'terrace_consensus' in row:
        profile['terrace_consensus']=row['terrace_consensus']
    def reconstructed(original):
        if not shell.is_volume or not np.allclose(original.bounds, shell.bounds, atol=.001, rtol=0):
            raise ValueError('Reconstruction does not match the source envelope')
        return shell
    result = package_shell(base, output, row['feature'], 'mapped_covered_ring', profile, reconstructed)
    shutil.copyfile(trial / 'cameras.json', output / 'cameras.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'trial', 'grade', 'output'):
        parser.add_argument(key, type=Path)
    print(json.dumps(package(**vars(parser.parse_args())), indent=2))
