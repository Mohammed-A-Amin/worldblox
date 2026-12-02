"""Recover relative camera poses along the drive past the Magnes street facade."""
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import pycolmap as pc

sys.path.append(str(Path(__file__).resolve().parents[2]/'berkeley/kartaview-facades'))
from fetch import retrieve,CACHE

root=Path('build/magnes-drive')
images=root/'images'
images.mkdir(parents=True,exist_ok=True)
meta=json.load(gzip.open('research/berkeley/kartaview-camera-metadata.json.gz'))
rows=[dict(zip(meta['columns'],v)) for v in meta['rows']]
frames=[r for r in rows if r['sequenceId']=='1966425' and 478<=int(r['sequenceIndex'])<=484]
prev={r['id']:r for r in json.loads(Path('build/berkeley-joined-landings/magnes-images.json').read_bytes())}
def get(row):return prev.get(row['id']) or retrieve(row)
with ThreadPoolExecutor(4) as pool:receipts=list(pool.map(get,frames))
(root/'receipts.json').write_text(json.dumps(receipts,indent=2))
for r in receipts:
    if r.get('sha1') and not (images/(r['id']+'.jpg')).exists():os.link(CACHE/(r['sha1']+'.jpg'),images/(r['id']+'.jpg'))
db=root/'features.db'; sparse=root/'sparse';sparse.mkdir(exist_ok=True)
pc.extract_features(db,images,camera_mode=pc.CameraMode.SINGLE,extraction_options={'num_threads':4},device=pc.Device.cpu)
pc.match_exhaustive(db,matching_options={'num_threads':4},device=pc.Device.cpu)
models=pc.incremental_mapping(db,images,sparse,options={'num_threads':4,'random_seed':42,'min_model_size':3,'mapper':{'init_min_tri_angle':4,'init_max_forward_motion':.999,'init_min_num_inliers':40}})
result=[dict(frames=m.num_reg_images(),points=m.num_points3D(),mean_reprojection_px=m.compute_mean_reprojection_error()) for m in models.values()]
Path(__file__).with_name('magnes-drive.json').write_text(json.dumps(result,indent=2))
