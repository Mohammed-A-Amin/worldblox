"""Validate every local mesh and material in a single native campus place."""
import argparse
import base64
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from audit_native_walls import streamed_values
from benchmark_native import once, read
from worldblox.export import write_json


def channels(path, expected_meshes, expected_images):
    """Stream per-key chunks without loading every material and mesh together."""
    current = None
    chunks = defaultdict(dict)
    for (kind, key, chunk), data in streamed_values(path, {'Geometry', 'Images'}):
        identity = kind, key
        if current is not None and current != identity:
            yield (*current, chunks.pop(current))
        expected = expected_meshes if kind == 'Geometry' else expected_images
        if key not in expected or chunk in chunks[identity]:
            raise ValueError(f'Invalid {kind} key or duplicate chunk {key} / {chunk}')
        chunks[identity][chunk] = data
        current = identity
    if current is not None:
        yield (*current, chunks.pop(current))


def verify(folder):
    place = once(folder)
    metadata = None
    module_ids = set()
    for parts, source in streamed_values(place, {'manifest', 'LocalFacadePlacements', 'FacadeBatches'}):
        data = json.loads(source)
        if parts[0] == 'manifest':
            metadata = data
            continue
        for row in data['modules'] if parts[0] == 'LocalFacadePlacements' else data:
            if row['id'] in module_ids:
                raise ValueError(f'Facade module repeated {row["id"]}')
            module_ids.add(row['id'])
    if metadata is None or metadata['metersPerStud'] != .28:
        raise ValueError('Missing native manifest or incorrect scale')
    manifest = read(folder/'Rebuilt/geometry/manifest.json')
    if len(manifest['tiles'])!=66 or len(manifest['features'])!=400:
        raise ValueError('The packed scene has a different campus extent')
    if read(place.with_name('conversion.json')) != {'place':place.name, **metadata}:
        raise ValueError('Packed scene and external manifest disagree')
    meshes = {r['key']:r for r in metadata['meshes']}
    images = metadata['images']
    if len(meshes) != len(metadata['meshes']) or sum(r['faces'] for r in meshes.values()) != metadata['triangles']:
        raise ValueError('Packed mesh inventory is inconsistent')
    seen = set()
    for kind,key,chunk_map in channels(place,meshes,images):
        if (kind,key) in seen:
            raise ValueError(f'Repeated payload block {kind} {key}')
        seen.add((kind,key))
        blob = base64.b64decode(''.join(chunk_map[i] for i in sorted(chunk_map)),validate=True)
        if kind == 'Images':
            dims = images[key]
            if len(dims)!=2 or not all(isinstance(n,int) and 0<n<=1024 for n in dims) or len(blob)!=4*np.prod(dims):
                raise ValueError(f'Invalid RGBA image {key}')
            continue
        item = meshes[key]
        if len(item['center'])!=3 or not np.isfinite(item['center']).all() or not set(item['maps'].values())<=images.keys():
            raise ValueError(f'Invalid mesh center or referenced image {key}')
        widths=(3,3,2,4)
        counts=item['counts']
        if len(counts) not in (3,4) or not all(0<n<=65536 for n in counts) or item['faces']<=0:
            raise ValueError(f'Mesh indexing tables invalid {key}')
        offset=0
        for i,count in enumerate(counts):
            dtype=np.dtype('<f4' if i<3 else 'u1')
            values=np.frombuffer(blob,dtype=dtype,count=count*widths[i],offset=offset)
            if i<3 and not np.isfinite(values).all():
                raise ValueError(f'Nonfinite geometry attributes {key}')
            offset+=values.nbytes
        corners=np.frombuffer(blob,dtype='<u2',offset=offset).reshape(item['faces']*3,len(counts))
        if np.any(corners.max(axis=0)>=counts):
            raise ValueError(f'Out-of-bounds native mesh indices {key}')
    if seen != ({('Geometry',k) for k in meshes} | {('Images',k) for k in images}):
        raise ValueError('Missing native geometry or image payload')
    with place.open('rb') as stream:
        digest = file_digest(stream,'sha256').hexdigest()
    return dict(tile_count=len(manifest['tiles']), mapped_features=len(manifest['features']),
                meters_per_stud=metadata['metersPerStud'], mesh_parts=len(meshes),
                material_images=len(images), procedural_modules=len(module_ids),
                triangles=metadata['triangles'], sha256=digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('place_folder',type=Path)
    args = parser.parse_args()
    result = verify(args.place_folder)
    write_json(args.place_folder/'Native payload verification.json', result)
    print(json.dumps(result,indent=2),flush=True)
