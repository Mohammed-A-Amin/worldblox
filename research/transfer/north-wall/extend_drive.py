"""Extend the same drive before the intersection for independent roadway control."""
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import pycolmap as pc
sys.path.append(str(Path(__file__).resolve().parents[2]/'berkeley/kartaview-facades'))
from fetch import retrieve,CACHE


def run():
    root=Path('build/north-gate-street')
    out=root/'long-drive';out.mkdir(exist_ok=True)
    images=out/'images';images.mkdir(exist_ok=True)
    m=json.load(gzip.open('research/berkeley/kartaview-camera-metadata.json.gz'))
    rows=[dict(zip(m['columns'],v)) for v in m['rows']]
    frames=[v for v in rows if v['sequenceId']=='1309465' and 56<=int(v['sequenceIndex'])<=68]
    prior={r['id']:r for name in ['retrieval.json','neighbors.json'] for r in json.loads((root/name).read_bytes())}
    def get(v):return prior[v['id']] if v['id'] in prior else retrieve(v)
    with ThreadPoolExecutor(max_workers=8) as pool: receipts=list(pool.map(get,frames))
    (out/'retrieval.json').write_text(json.dumps(receipts,indent=2))
    for r in receipts:
        if r.get('sha1'):
            dst=images/(r['id']+'.jpg')
            if not dst.exists():shutil.copyfile(CACHE/(r['sha1']+'.jpg'),dst)
    db=out/'matches.db'
    pc.extract_features(db,images,camera_mode=pc.CameraMode.SINGLE,extraction_options={'num_threads':4},device=pc.Device.cpu)
    pc.match_exhaustive(db,matching_options={'num_threads':4},device=pc.Device.cpu)
    sparse=out/'sparse';sparse.mkdir(exist_ok=True)
    return pc.incremental_mapping(db,images,sparse,options={'num_threads':4,'random_seed':42,'min_model_size':3,
        'mapper':{'init_min_tri_angle':4,'init_max_forward_motion':.999,'init_min_num_inliers':40}})


if __name__=='__main__':
    for m in run().values():print(m.num_reg_images(),m.num_points3D(),m.compute_mean_reprojection_error())
