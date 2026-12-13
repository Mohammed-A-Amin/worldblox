"""Check the measured RSF gallery and both approaches against the packed V6 campus."""
import json
from pathlib import Path

import numpy as np
import trimesh

from benchmark_native import geometry_columns, load_place, once
from worldblox.experiment import mesh_heights

HERE=Path(__file__).resolve().parent
ROOT=Path("build/berkeley-campus-detail/ground-photo-campus-v6-verified")
SCOPE=HERE.parent
HOST="r05_c02_w24025442_0_0_0_building"


def mesh_for(xyz):
    return trimesh.Trimesh(xyz.reshape(-1,3),np.arange(xyz.size//3).reshape(-1,3),process=False)


def main():
    controls=json.loads((SCOPE/"rsf-gallery-collision.json").read_bytes())
    p=controls["profile"]
    origin=np.array(json.loads((ROOT/"Rebuilt/geometry/manifest.json").read_bytes())[
        "assembled_origin_east_up_south_m"])
    payload,_,blobs,_,_=load_place(once(ROOT))
    axis,edge=np.array(p["basis"]).T
    start=np.asarray(p["start"])
    span=p["length_m"]
    nearby=("r05_c01_","r05_c02_","r05_c03_","r04_c02_","r04_c03_")
    ground=[]
    geometry={}
    for row in payload["meshes"]:
        name=row["node"]
        if HOST not in name and not (row.get("walkable") and name.startswith(nearby) and "building" not in name):
            continue
        vertices=(geometry_columns(row,blobs[row["key"]])[0]+row["center"])*payload["metersPerStud"]+origin
        if HOST in name:
            geometry.setdefault(name,[]).append(vertices)
            continue
        xy=vertices[:,:,[0,2]]-start
        local=np.stack((xy@axis,xy@edge),axis=-1)
        hit=((local.max(axis=1)>[-5,-4])&(local.min(axis=1)<[span+5,4])).all(axis=1)
        if hit.any():
            ground.append(mesh_for(vertices[hit]))
    walking=trimesh.util.concatenate(ground)
    stationed=np.r_[np.arange(-3.,3.01,.08),np.arange(span-3.,span+3.01,.08)]
    lateral=np.array([-.70,-.35,0,.35,.70])
    xy=(start+stationed[:,None,None]*axis+lateral[None,:,None]*edge).reshape(-1,2)
    probes=mesh_heights(walking,xy).reshape(len(stationed),len(lateral))
    ideal=np.interp(stationed,*np.asarray(p["floor_sections"]).T)
    result={"profile_length_m":span,"v6_approaches":{},"host_nodes":{key:sum(len(v) for v in value)
            for key,value in geometry.items()}}
    for title,station in (("start",0.),("end",span)):
        before=((stationed>=station-1.25)&(stationed<=station-.25)) if title=="start" else (
            (stationed>=station+.25)&(stationed<=station+1.25))
        rows=probes[before]
        center=rows[:,2]
        errors=center-np.interp(station,*np.asarray(p["floor_sections"]).T)
        result["v6_approaches"][title]={"native_lane_hits":int(np.isfinite(rows).sum()),"probes":int(rows.size),
              "native_center_error_to_surveyed_gallery_floor_m":[float(np.nanmin(errors)),float(np.nanmedian(errors)),float(np.nanmax(errors))]
              if np.isfinite(errors).any() else None}
    s=np.linspace(0,span,275)
    rz=mesh_heights(walking,start+s[:,None]*axis)
    surveyed=np.interp(s,*np.asarray(p["floor_sections"]).T)
    over=(rz>surveyed+.10)
    result["recess_v6_native_underlay_checks"]={"native_floor_support":int(np.isfinite(rz).sum()),
                       "probes":len(rz),"sampled_native_underlay_more_than_10cm_above_surveyed_floor":int(over.sum()),
                       "highest_native_underlay_error_m":float(np.nanmax(rz-surveyed)) if np.isfinite(rz).any() else None}
    curves={"station_m":stationed.tolist(),"native_floor_m":[[None if not np.isfinite(v) else float(v) for v in row] for row in probes],
            "gallery_floor_m":ideal.tolist()}
    (HERE/"v6-safety.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (HERE/"approach-profiles.json").write_text(json.dumps(curves,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
