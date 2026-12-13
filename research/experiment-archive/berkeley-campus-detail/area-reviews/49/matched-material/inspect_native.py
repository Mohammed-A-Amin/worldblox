"""Measure the v4 Hearst patch's true packed material and adjacent UV transforms."""
import json
from pathlib import Path

import numpy as np

from benchmark_native import geometry_columns, load_place, once
from native_hearst_mining_front import PREFIX, FEATURE

HERE=Path(__file__).resolve().parent
ROOT=Path("build/berkeley-campus-detail/ground-photo-campus-v4-verified")
DONOR=PREFIX+"0_0_building-wall-finish"
TARGET=PREFIX+"ground_photo_granite"


def frame_observations(meta,blobs,manifest):
    origin=np.array(manifest["assembled_origin_east_up_south_m"])
    frames=json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]
    donor,=[part for part in meta["meshes"] if part["node"]==DONOR]
    target,=[part for part in meta["meshes"] if part["node"]==TARGET]
    coordinates={}
    output={}
    for part in (donor,target):
        positions,normals,uv,*color=geometry_columns(part,blobs[part["key"]])
        xyz=(positions+part["center"])*meta["metersPerStud"]
        unit=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
        area=np.linalg.norm(unit,axis=1)
        normal=np.divide(unit,area[:,None],out=np.zeros_like(unit),where=(area>1e-10)[:,None])
        xyz+=origin
        coordinates[part["node"]]=(xyz,normal,uv)
        output[part["node"]]={"triangles":len(xyz),"native_material_images":part["maps"],
                               "unique_packed_colors":np.unique(color[0].reshape(-1,4),axis=0).tolist() if color else None}
    xyz,normal,uv=coordinates[DONOR]
    orientation=np.unique(normal[np.linalg.norm(normal,axis=1)>.9].round(4),axis=0)
    output["normal_groups"]=orientation.tolist()
    output["faces"]=len(xyz)
    for id in ("0009","0010"):
        w=frames[f"{FEATURE}-e{id}"]
        outward=np.asarray(w["outward"])
        at=np.asarray(w["start"])
        along=np.asarray(w["axis"])
        delta=xyz[:,:,[0,2]]-at
        s=delta@along
        d=delta@outward
        match=(abs(d).max(axis=1)<.016)&(normal[:,[0,2]]@outward>.999)&(s.min(axis=1)>-.035)&(s.max(axis=1)<w["length_m"]+.035)
        points=xyz[match].reshape(-1,3)
        uv0=uv[match].reshape(-1,2)
        coord=np.c_[(points[:,[0,2]]-at)@(-along),points[:,1],np.ones(len(points))]
        affine=np.linalg.lstsq(coord,uv0,rcond=None)[0]
        error=abs(coord@affine-uv0)
        output[id]={"donor_faces":int(match.sum()),"normal_outward":outward.tolist(),
                    "packed_uv_affine":affine.tolist(),"max_source_uv_residual":float(error.max())}
    return output


def main():
    payload,_,blobs,_,_=load_place(once(ROOT))
    manifest=json.loads((ROOT/"Rebuilt/geometry/manifest.json").read_bytes())
    output=frame_observations(payload,blobs,manifest)
    (HERE/"material-inspection.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
