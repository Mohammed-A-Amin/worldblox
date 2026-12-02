"""Place assembled-coordinate surveyed walking surfaces in their owning campus tiles."""
import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path

import manifold3d
import numpy as np
import trimesh

from li_ka_members import RoofAssembly, append_mesh
from worldblox.export import MAX_TRIANGLES
from worldblox.verify import verify


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def package(base, source_export, output, paths, *, node_suffix='survey_concrete_approach', manifest_key='survey_approach_surfaces'):
    manifest = json.loads((base / 'manifest.json').read_bytes())
    quality = json.loads((base / 'quality.json').read_bytes())
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    source = json.loads((source_export / 'manifest.json').read_bytes())
    if source['bounds_wsen'] != manifest['bounds_wsen']:
        raise ValueError('Source and target must use the same projected campus grid')
    source_origin = np.asarray(source['assembled_origin_east_up_south_m'])
    additions = {}
    for path in paths:
        mesh = trimesh.load_mesh(path, process=False)
        # The landing exporter closes each measured cell independently. Remove
        # internal shared faces while preserving distinct point-touching shells.
        pieces = mesh.split(only_watertight=False)
        if len(pieces) > 1:
            solids = [manifold3d.Manifold(manifold3d.Mesh(p.vertices.astype("f4"), p.faces.astype("u4"))) for p in pieces]
            union = manifold3d.Manifold.batch_boolean(solids, manifold3d.OpType.Add)
            if union.status() != manifold3d.Error.NoError:
                raise ValueError(f'Could not union surface cells in {path}')
            packed = union.simplify(.003).to_mesh()
            color = mesh.visual.vertex_colors[0].copy()
            mesh = trimesh.Trimesh(packed.vert_properties[:, :3], packed.tri_verts, process=False)
            mesh.visual.vertex_colors = color
        if not mesh.is_volume or len(mesh.faces) > MAX_TRIANGLES:
            raise ValueError(f'Invalid surveyed surface: {path}')
        mesh.apply_translation(source_origin - origin)
        bounds = mesh.bounds[:, [0, 2]] + origin[[0, 2]]
        owners = [tile for tile in manifest['tiles']
                  if np.all(bounds[0] >= np.asarray(tile['bounds_east_south_m'][:2]) - .00005)
                  and np.all(bounds[1] <= np.asarray(tile['bounds_east_south_m'][2:]) + .00005)]
        if len(owners) != 1:
            raise ValueError(f'Expected a single owning tile for {path}')
        tile, = owners
        mesh.apply_translation(-np.asarray(tile['translation_in_assembled_m']))
        additions.setdefault(tile['id'], []).append((path, mesh))

    shutil.copytree(base, output, ignore=shutil.ignore_patterns('*.png', '*.jpg', 'verification.json'))
    campus = output / 'campus.glb'
    assembly = RoofAssembly(campus.read_bytes())
    for tile in manifest['tiles']:
        if tile['id'] not in additions:
            continue
        local_path = output / tile['glb']
        local = RoofAssembly(local_path.read_bytes())
        for path, mesh in additions[tile['id']]:
            name = f"{tile['id']}_{path.stem}_{node_suffix}"
            for raw in (assembly, local):
                if name in raw.nodes:
                    raise ValueError(f'Duplicate surface {name}')
                append_mesh(raw, name, mesh, tile['id'] + '_ground')
            tile.setdefault(manifest_key, []).append(dict(node=name, source=str(path), source_origin_m=source_origin.tolist(), sha256=sha256(path.read_bytes()).hexdigest()))
            tile['meshes'] += 1
            tile['triangles'] += len(mesh.faces)
            quality['mesh_count'] += 1
            quality['triangles'] += len(mesh.faces)
            quality['largest_mesh_triangles'] = max(quality['largest_mesh_triangles'], len(mesh.faces))
        local.write(local_path)
        tile['sha256'] = sha256(local_path.read_bytes()).hexdigest()
    assembly.write(campus)
    manifest.update(assembly_sha256=sha256(campus.read_bytes()).hexdigest(), assembly_bytes=campus.stat().st_size)
    write_json(output / 'manifest.json', manifest)
    write_json(output / 'quality.json', quality)
    verify(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'source_export', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('surfaces', type=Path, nargs='+')
    args = parser.parse_args()
    package(args.base, args.source_export, args.output, args.surfaces)
