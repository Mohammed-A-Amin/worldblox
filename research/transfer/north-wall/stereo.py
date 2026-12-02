"""Recover the street-camera trajectory and triangulate manually corresponding window joints."""
import json
import shutil
from pathlib import Path
import numpy as np
import pycolmap as pc
from scipy.linalg import orthogonal_procrustes
from PIL import Image
from studio_grid import panels


def run():
    base=Path('build/north-gate-street')
    receipts=sum([json.loads((base/name).read_bytes()) for name in ['retrieval.json','neighbors.json']],[])
    root=base/'stereo'
    root.mkdir(exist_ok=True)
    imgs=root/'images';imgs.mkdir(exist_ok=True)
    for r in receipts:
        if r['sequence']=='1309465':
            src=Path('.cache/kartaview-facades')/(r['sha1']+'.jpg')
            target=imgs/(r['id']+'.jpg')
            if not target.exists():shutil.copyfile(src,target)
    db=root/'matching.db'
    if not db.exists():
        pc.extract_features(db,imgs,camera_mode=pc.CameraMode.SINGLE,extraction_options={'num_threads':4},device=pc.Device.cpu)
        pc.match_exhaustive(db,matching_options={'num_threads':4},device=pc.Device.cpu)
    out=root/'sparse';out.mkdir(exist_ok=True)
    if (out/'0/images.bin').exists():model=pc.Reconstruction(out/'0')
    else:
        models=pc.incremental_mapping(db,imgs,out,options={'num_threads':4,'random_seed':42,'min_model_size':3,
          'mapper':{'init_min_tri_angle':4,'init_max_forward_motion':.999,'init_min_num_inliers':40}})
        if not models:raise ValueError('No trajectory recovered')
        model=max(models.values(),key=lambda m:m.num_reg_images())
    by_name={im.name.split('.')[0]:im for im in model.images.values() if im.has_pose}
    report=dict(cameras=list(by_name),points=model.num_points3D(),mean_scene_reprojection_px=model.compute_mean_reprojection_error())
    views=[]
    for (key,d),offset in zip(panels.items(),[(2400,300),(2750,0)]):
        if key not in by_name:
            print(json.dumps(report));return
        im=by_name[key];cam=model.camera(im.camera_id);pose=im.cam_from_world()
        xy=np.array(d['head']+d['transom']+d['lower'],dtype=float)/2+offset
        views.append((pose,cam,xy))
    xyz=[];errs=[]
    for i in range(len(views[0][2])):
        design=[]
        for pose,cam,xy in views:
            uv=cam.cam_from_img(xy[i]);P=pose.matrix()
            design.extend([uv[0]*P[2]-P[0],uv[1]*P[2]-P[1]])
        h=np.linalg.svd(design)[2][-1];q=h[:3]/h[3]
        xyz.append(q)
        errs.append([float(np.linalg.norm(cam.img_from_cam(pose*q)-xy[i])) for pose,cam,xy in views])
    xyz=np.array(xyz)
    # Metric scale from relative camera travel, independent of the photo homography.
    import gzip
    from worldblox.grid import Grid
    meta=json.load(gzip.open('research/berkeley/kartaview-camera-metadata.json.gz'))
    gps={}
    for row in meta['rows']:
        v=dict(zip(meta['columns'],row))
        if v['id'] in by_name:gps[v['id']]=np.array(Grid().project(float(v['lng']),float(v['lat'])))
    names=sorted(by_name)
    centers=np.array([by_name[k].projection_center() for k in names]);loc=np.array([gps[k] for k in names])
    travel=np.linalg.norm(np.diff(loc,axis=0),axis=1)/np.linalg.norm(np.diff(centers,axis=0),axis=1)
    scale=np.median(travel)
    horizontal=np.linalg.norm(np.diff(xyz[:5],axis=0),axis=1)*scale
    vertical=np.linalg.norm(xyz[5:10]-xyz[:5],axis=1)*scale
    report.update(camera_params=views[0][1].params.tolist(),scale_ratios=travel.tolist(),upper_bay_widths_m=horizontal.tolist(),
           upper_row_heights_m=vertical.tolist(),reprojection_errors_px=errs,points_in_sfm=xyz.tolist(),
           plane_residuals_m=(np.linalg.svd(xyz-xyz.mean(axis=0))[2][-1]@(xyz-xyz.mean(axis=0)).T*scale).tolist())
    print(json.dumps(report,indent=2))


if __name__=='__main__':run()
