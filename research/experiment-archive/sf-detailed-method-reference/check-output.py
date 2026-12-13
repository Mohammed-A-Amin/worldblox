from collections import Counter
from pathlib import Path
import hashlib, json, sys, time
import numpy as np
root=Path.cwd();sys.path.insert(0,str(root/'research/berkeley/accuracy-pilot'))
from benchmark_native import load_place,geometry_columns,once
directory=Path(__file__).parent
path=once(directory);receipt=json.loads((directory/'Generation evidence.json').read_text())
manifest,recipe,geom,images,runtime=load_place(path)
assert receipt['studio_places'][0]['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
triangles,vertices,geometry_keys=0,0,set()
lo,hi=np.full(3,np.inf),np.full(3,-np.inf)
for m in manifest['meshes']:
    key=m['key'];assert key not in geometry_keys;geometry_keys.add(key)
    corners=geometry_columns(m,geom[key]);assert all(np.isfinite(c).all() for c in corners)
    p=corners[0]+m['center'];lo=np.minimum(lo,p.min((0,1)));hi=np.maximum(hi,p.max((0,1)))
    triangles+=len(p);vertices+=m['counts'][0]
    assert set(m['maps'].values())<=images.keys()
for key,(w,h) in manifest['images'].items():assert len(images[key])==w*h*4
assert len(geometry_keys)==len(geom) and len(images)==len(manifest['images'])
assert triangles==manifest['triangles']
assert len(recipe['modules'])==receipt['facade_modules']
assert {x['kit'] for x in recipe['modules']}==set(recipe['kits'])
bounds=np.array(manifest['bounds'])
bounds_error=float(np.max(np.abs(np.array([lo,hi])-bounds)));assert bounds_error<.05
verified={'path':str(path.relative_to(directory)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'all_mesh_chunks_decoded':len(geom),'all_referenced_positions_normals_uvs_colors_finite':True,'all_geometry_indices_resolved':True,'image_buffers_correct_size':len(images),'mesh_triangles':triangles,'mesh_vertices_across_chunks':vertices,'collision_chunks':sum(bool(m.get('walkable')) for m in manifest['meshes']),'max_bbox_delta_studs':bounds_error,'facade_placements':len(recipe['modules']),'referenced_kits':len(recipe['kits']),'saved_studio_views':recipe['views'],'live_studio_test':False}
(directory/'native-payload-check.json').write_text(json.dumps(verified,indent=2))
print({k:v for k,v in verified.items() if k!='saved_studio_views'})
