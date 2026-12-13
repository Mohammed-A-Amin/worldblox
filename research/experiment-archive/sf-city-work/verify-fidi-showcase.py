from pathlib import Path
from hashlib import file_digest
import json
import os
import sys
import numpy as np

project = Path.cwd()
sys.path.insert(0,str(project/'research/berkeley/accuracy-pilot'))
from benchmark_native import load_place,geometry_columns
region = project/'build/sf-city-work/fidi-waterfront-native'
dest = project/'build/san-francisco-detailed/Northeast San Francisco'
evidence = json.loads((region/'Generation evidence.json').read_bytes())
geoman = json.loads((region/'Rebuilt/geometry/manifest.json').read_bytes())
original = region/evidence['studio_places'][0]['path']
with original.open('rb') as f:
    digest = file_digest(f,'sha256').hexdigest()
assert digest == evidence['studio_places'][0]['sha256']
assert evidence['geometry_path']=='compiler to native MeshParts' and not evidence['tile_checks']['meshes_with_topology_defects']
assert not evidence['unsupported_facade_modules']
meta, recipe, meshes, images, runtime = load_place(original)
triangles = 0
seen = set()
for mesh in meta['meshes']:
    key = mesh['key']
    assert key not in seen and set(mesh['maps'].values()) <= images.keys()
    seen.add(key)
    attrs = geometry_columns(mesh,meshes[key])
    assert all(np.isfinite(a).all() for a in attrs)
    triangles += len(attrs[0])
for key, (w,h) in meta['images'].items():
    assert len(images[key])==w*h*4
assert triangles==meta['triangles'] and seen==meshes.keys()
assert len(recipe['modules'])==evidence['facade_modules'] and {m['kit'] for m in recipe['modules']}==set(recipe['kits'])
assert all(np.isfinite(v).all() for v in [v['eye'] for v in recipe['views']]+[v['target'] for v in recipe['views']])
assert geoman['meters_per_stud']==.28
output=dest/'Financial District and Embarcadero.rbxlx'
if not output.exists():
    os.link(original,output)
with output.open('rb') as f:
    assert file_digest(f,'sha256').hexdigest()==digest
report={'place':output.name,'sha256':digest,'compiler':evidence['geometry_path'],'scale_m_per_stud':geoman['meters_per_stud'],
        'bounds_wsen':geoman['bounds_wsen'],'width_m':geoman['width_m'],'height_m':geoman['height_m'],
        'tiles':evidence['tile_checks']['tiles'],'building_feature_ids':evidence['tile_checks']['unique_building_features'],
        'facade_placements':len(recipe['modules']),'kits':len(recipe['kits']),'openings':evidence['recessed_facades']['openings'],
        'native_mesh_chunks':len(seen),'native_triangles':triangles,'texture_buffers':len(images),'checks':'Validated all indexed positions, normals, UVs, colors, texture byte counts, kit references and camera coordinates. Native storage hash matches original compiler output.',
        'terrain_edges_checked':evidence['tile_checks']['shared_terrain_edges_checked'],'paving_probes':evidence['paving'],
        'unsupported_facade_modules':evidence['unsupported_facade_modules'],'place_bytes':output.stat().st_size,
        'live_studio_test':False}
(dest/'fidi-showcase-verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
