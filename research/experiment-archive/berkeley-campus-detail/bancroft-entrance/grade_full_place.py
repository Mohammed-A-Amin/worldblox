"""Read back the rebuilt entrance from the full native place, without loading Studio."""
import argparse
from pathlib import Path

import numpy as np

from check_replay import decode, metric, raw_holdout, read
from ground_photo_bancroft_entrance import APRON_EDGE, CONNECTOR_END, FRAME, pose_for, profile_pieces
from worldblox.export import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("receipt",type=Path)
    args=p.parse_args()
    meta=read(args.folder/"Rebuilt/geometry/manifest.json")
    origin=np.asarray(meta["assembled_origin_east_up_south_m"])
    pose=pose_for(FRAME,origin)
    packed,walk,marked=decode(args.folder,origin,pose)
    assert len(marked)==1 and "concrete_bancroft" in marked[0]
    new = [name for name in packed.geometry if "_bancroft_" in name]
    assert any("handrails" in name for name in new)
    assert any("limestone" in name for name in new)
    rows=[]
    for s0,s1,d0,d1,y in profile_pieces()[:-1]:
        for s in np.linspace(s0+.075,s1-.075,31):
            rows.extend((s,d,y) for d in np.linspace(d0+.04,d1-.04,13))
    treads=np.array(rows)
    treads_error=abs(metric(walk,treads[:,:2],pose,origin)-treads[:,2])
    assert np.isfinite(treads_error).all() and treads_error.max()<.003
    ds=np.linspace(28.4,CONNECTOR_END+.24,230)
    side=np.c_[ds,np.full(len(ds),1.09)]
    side_heights=metric(walk,side,pose,origin)
    assert np.isfinite(side_heights).all()
    side_grade=abs(np.diff(side_heights[:-8]))/np.diff(ds[:-8])
    assert side_grade.max()<.084
    transition=np.array([[27.385,APRON_EDGE-.016],[27.385,APRON_EDGE+.016]])
    seam=float(abs(np.diff(metric(walk,transition,pose,origin)))[0])
    assert seam<.07
    held=raw_holdout()
    error=abs(metric(walk,held[:,:2],pose,origin)-held[:,2])
    assert np.isfinite(error).all() and np.nanmean(error)<.085 and (error<=.15).sum()>=62
    write_json(args.receipt,dict(treads_support_probes=len(treads),treads_max_y_error_m=float(treads_error.max()),
                                 visible_parts=new,walkable_parts=marked,native_apron_step_m=seam,
                                 side_centerline_max_grade=float(side_grade.max()),
                                 independent_lidar_count=len(held),independent_lidar_mae_m=float(error.mean()),
                                 independent_lidar_within_15cm=int((error<=.15).sum())))


if __name__=="__main__":
    main()
