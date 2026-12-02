"""Recover a street-side reconstruction from consecutive views before turning to facade localization."""
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import pycolmap as pc
sys.path.append(str(Path(__file__).resolve().parents[2]/"berkeley/kartaview-facades"))
from fetch import retrieve,CACHE
from worldblox.export import write_json


def run(root):
    catalog=json.load(gzip.open("research/berkeley/kartaview-camera-metadata.json.gz"))
    rows=[dict(zip(catalog["columns"],r)) for r in catalog["rows"]]
    selected=[r for r in rows if r["sequenceId"]=="1309457" and 403<=int(r["sequenceIndex"])<=415]
    cached=root/"westbound/receipts.json"
    if not cached.exists():cached=root/"street-frames.json"
    previous={r["id"]:r for r in json.loads(cached.read_bytes()) if "sha1" in r} if cached.exists() else {}
    with ThreadPoolExecutor(5) as pool:
        receipts=list(pool.map(lambda r:previous.get(r["id"]) or retrieve(r),selected))
    out=root/"westbound";out.mkdir(parents=True,exist_ok=True)
    write_json(out/"receipts.json",receipts)
    images=out/"images";images.mkdir(exist_ok=True)
    for r in receipts:
        dest=images/(r["id"]+".jpg")
        if "sha1" in r and not dest.exists():os.link(CACHE/(r["sha1"]+".jpg"),dest)
    db=out/"compact.db";sparse=out/"sparse";sparse.mkdir(exist_ok=True)
    pc.extract_features(db,images,camera_mode=pc.CameraMode.SINGLE,extraction_options={"num_threads":1,"max_image_size":1400},device=pc.Device.cpu)
    pc.match_exhaustive(db,matching_options={"num_threads":1},device=pc.Device.cpu)
    models=pc.incremental_mapping(db,images,sparse,options={"num_threads":4,"random_seed":42,"min_model_size":3,
        "mapper":{"init_min_tri_angle":4,"init_max_forward_motion":.999,"init_min_num_inliers":40}})
    write_json(out/"models.json",[dict(frames=m.num_reg_images(),points=m.num_points3D(),mean_reprojection_px=m.compute_mean_reprojection_error()) for m in models.values()])

if __name__=="__main__":run(Path(sys.argv[1]))
