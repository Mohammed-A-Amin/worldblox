"""Check every proposed opaque-projection suppression against the actual v2 kit footprint."""
import json
from pathlib import Path

import numpy as np
import shapely
from shapely import box
import trimesh

from benchmark_native import geometry_columns,load_place,once
from worldblox.experiment import mesh_heights

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
FEATURE="w24024351"
WALL=FEATURE+"-0-3"


def mesh_of(xyz):
    return trimesh.Trimesh(xyz.reshape(-1,3),np.arange(xyz.size//3).reshape(-1,3),process=False)


def main():
    data=json.loads((BASE/"verification.json").read_bytes())
    controls=data["transform"]
    origin=np.array(controls["assembled_origin_east_up_south_m"])
    reference=np.array(controls["survey_a_east_south_m"])
    along=np.array(controls["survey_axis_north_corner_toward_south_corner"])
    outward=np.array(controls["survey_outward"])
    offset=origin[[0,2]]-reference
    transform=np.array([[*([along[0],0,along[1]]),along@offset],[0,1,0,origin[1]],
                         [outward[0],0,outward[1],outward@offset],[0,0,0,1]])
    payload,recipe,blobs,_,_=load_place(once(ROOT/"ground-photo-campus-v2"))
    named=[p for p in recipe["modules"] if p.get("wall")==WALL]
    kit_names={f"Kit-{p['kit']}" for p in named}
    kits={}
    support=[]
    for row in payload["meshes"]:
        name=row["node"]
        kit=name in kit_names
        walk=row.get("walkable") and name.startswith(("r00_c04_","r00_c05_","r01_c04_","r01_c05_")) and "_building" not in name
        if not (kit or walk):
            continue
        xyz=(geometry_columns(row,blobs[row["key"]])[0]+row["center"])*payload["metersPerStud"]
        if kit:
            kits.setdefault(name,[]).append(xyz)
        elif walk:
            local=mesh_of(xyz).apply_transform(transform).triangles
            p=local[:,:,[0,2]]
            keep=((p.max(axis=1)>[14.,2.9])&(p.min(axis=1)<[19.5,3.9])).all(axis=1)
            if keep.any():
                support.append(mesh_of(local[keep]))
    low_s,low_y,high_s,high_y=data["projection"]["survey_component"]["bounds"]
    window=box(low_s,low_y,high_s,high_y)
    ids=set(data["projection"]["suppressed_modules"])
    suppressed,other=[],[]
    for item in named:
        xyz=np.concatenate(kits["Kit-"+item["kit"]])
        x,z=item["along"]
        rotation=np.array([[x,0,-z],[0,1,0],[z,0,x]])
        scale=np.array([item.get(k,1) for k in ("widthScale","heightScale","depthScale")])
        placed=(xyz*scale)@rotation.T+item["xyz"]
        entries=trimesh.transform_points(placed.reshape(-1,3),transform).reshape(-1,3,3)
        polygons=shapely.polygons(entries[:, :, :2])
        geometry=shapely.union_all(polygons[shapely.area(polygons)>1e-9])
        if geometry.area==0:
            continue
        overlap=float(geometry.intersection(window).area)
        if overlap<=1e-7 and item["id"] not in ids:
            continue
        row={"id":item["id"],"kit":item["kit"],"overlap_m2":overlap,
             "fraction_covered":overlap/geometry.area,"existing_outward_high_m":float(entries[:,:,2].max()),
             "bounds_section_station_elevation_m":list(geometry.bounds)}
        (suppressed if item["id"] in ids else other).append(row)
    head=np.array([[s,d] for s in np.linspace(low_s,high_s,41) for d in np.linspace(3.0,3.597,9)])
    floor=mesh_heights(trimesh.util.concatenate(support),head)
    result={"proposed_stock":suppressed,"retained_overlap":other,
            "walk_hits_beneath_projection":int(np.isfinite(floor).sum()),
            "minimum_headroom_m":float(low_y-np.nanmax(floor)),
            "all_four_fully_covered":len(suppressed)==4 and all(abs(p["fraction_covered"]-1)<1e-6 for p in suppressed),
            "other_stock_intrudes_past_survey_front":sum(p["existing_outward_high_m"]>3.597 for p in other)}
    (HERE/"packed-overlap.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
