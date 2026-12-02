"""Evaluate a horizontal pool surface from independent interior and perimeter estimates."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh

from grade import samples
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

sys.path.append(str(Path(__file__).resolve().parents[2] / 'berkeley/wall-observability'))
from setback_trial import RoofAssembly, digest


def dominant_height(poly, survey):
    xy = samples(poly)
    heights = survey.surface(*xy.T)
    heights = heights[np.isfinite(heights)]
    if len(heights) < 8:
        return None
    heights.sort()
    ends = np.searchsorted(heights, heights + .22, side='right')
    counts = ends - np.arange(len(heights))
    start = np.argmax(counts)
    if counts[start] < max(8, .4 * len(heights)):
        return None
    return float(np.median(heights[start:ends[start]]))


def run(base, output):
    manifest = json.loads((base / 'manifest.json').read_bytes())
    assert digest(base / 'campus.glb') == manifest['assembly_sha256']
    grid = Grid(manifest['bounds_wsen'])
    survey = prepare_survey(grid, Path('.cache/worldblox'))
    _, scenery, _ = load_map(grid, Path('.cache/osm'))
    scene = trimesh.load_scene(base / 'campus.glb', process=False)
    assembly = RoofAssembly((base / 'campus.glb').read_bytes())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    changes = {}
    for feature in scenery.features:
        if feature.tags.get('leisure') != 'swimming_pool' or feature.tags.get('location') != 'roof':
            continue
        poly = feature.geometry
        level = dominant_height(poly.buffer(-.4), survey)
        rim = dominant_height(poly.buffer(.9).difference(poly), survey)
        if level is None or rim is None or abs(level - rim) > .22:
            continue
        for node in scene.graph.nodes_geometry:
            if '_water_' not in node:
                continue
            transform, key = scene.graph[node]
            mesh = scene.geometry[key]
            offset = origin + transform[:3, 3]
            world = mesh.vertices + offset
            inside = shapely.contains_xy(poly.buffer(.005), world[:, 0], world[:, 2])
            faces = mesh.faces[inside[mesh.faces].all(axis=1)]
            if not len(faces) or level - np.median(world[faces, 1]) < .5:
                continue
            # Split vertices by face orientation so both slab surfaces stay level.
            for orientation, dz in [(1, 0), (-1, -.18)]:
                normals = np.cross(world[faces[:,1]]-world[faces[:,0]], world[faces[:,2]]-world[faces[:,0]])
                indices = np.unique(faces[orientation * normals[:,1] > 1e-8])
                mesh.vertices[indices, 1] = level + dz - offset[1]
            prim, = assembly.tree["meshes"][assembly.nodes[node]["mesh"]]["primitives"]
            assembly._append_vec3(prim, "POSITION", mesh.vertices)
            changes[node] = dict(feature=feature.id, surface=level, perimeter=rim)
    if not changes:
        raise ValueError('No supported raised pool')
    output.mkdir()
    assembly.write(output / 'campus.glb')
    # This experiment grades the assembled scene only.
    shutil.copyfile(base / 'manifest.json', output / 'source-manifest.json')
    (output / 'manifest.json').write_text(json.dumps({k:manifest[k] for k in ('bounds_wsen','assembled_origin_east_up_south_m')}))
    (output / 'changes.json').write_text(json.dumps(changes, indent=2))
    print(changes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.base, args.output)
