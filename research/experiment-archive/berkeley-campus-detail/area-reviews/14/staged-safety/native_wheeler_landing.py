"""Replay the surveyed south brick landing and fit the modeled center sill."""
import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
import shapely

from benchmark_native import children_by_name
from check_wheeler import (ARCH, AREA, BRICK, EVIDENCE, ORIGIN, SCALE, SCAN, TRIM, WOOD,
                           archived_brick, geo_summary, silhouette, stats, wall_pose)
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_corners, put_bytes

FLOOR = 89.88462068557739
TARGET = EVIDENCE["fit_coefficients"]["sill_m"]
DROP = FLOOR-TARGET
SPECS = {
    BRICK:("abd4f56e902515cf108741304d0a8919f1fd9f6afa407f8d5f229a41fe8dace7",
           [-363.0803614416026,116.34428160531179,297.2460330406909],40,0),
    ARCH:("76b019e7e36456689c9547c32babf2a86099f22a89f2bf3a20c5b18fc8603253",
          [-305.57090045777414,125.21293095179965,271.48175561836507],576,20),
    TRIM:("d7f39774e7da1589a020027747270c35bd0d69eae62ebfd4f6f83588fb54b867",
          [-305.4360345253136,143.0075738089425,271.95022912910116],4584,432),
    WOOD:("3bd43cb3e94defe73f46c247e349b9fe7d47f29c770cacce523710cba4a90908",
          [-305.4493729142383,122.05221666608537,271.9038965840834],324,36),
}
LIMITS = {ARCH:(1.46,.037,.083,89.886),TRIM:(1.65,.060,.274,89.886),
          WOOD:(.97,.099,.208,89.94)}


def scan_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def slit_mask(name,world):
    along,depth=np.moveaxis(wall_pose(world[:,:,[0,2]]),-1,0)
    ymax=world[:,:,1]
    xbound,lo,hi,top=LIMITS[name]
    return ((abs(along)<xbound)&(depth>lo)&(depth<hi)&(ymax>89.60)&(ymax<top))


def adjusted_arch(name,columns):
    out=[v.copy() for v in columns]
    mask=slit_mask(name,columns[0])
    if int(mask.sum())!=SPECS[name][3]:
        raise ValueError(f"Center Wheeler sill vertices differ in {name}")
    out[0][:,:,1][mask]-=DROP
    # Moving the horizontal foot down preserves the face planes on the vertical side pieces.
    return out


def archive_replacement(stock):
    resource=archived_brick()
    triangles=resource.triangles
    source=stock[0]
    cross=np.cross(source[:,1]-source[:,0],source[:,2]-source[:,0])
    cross_archive=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    original_footprint=silhouette(source[cross[:,1]>1e-8])
    archive_footprint=silhouette(triangles[cross_archive[:,1]>1e-8])
    if not original_footprint.is_valid or original_footprint.symmetric_difference(archive_footprint).area>.000025:
        raise ValueError("Wheeler archived paving plan changed outside its surveyed scope")
    uv=resource.visual.uv[resource.faces].copy()
    uv[:,:,1]=1-uv[:,:,1]
    # Both brick sources use the same world-aligned top-layer texture phase.
    tops=cross_archive[:,1]>1e-8
    st=cross[:,1]>1e-8
    expected=source[st][:,:,[0,2]]*np.array([.625,1.25])+[0.,1.]
    new=triangles[tops][:,:,[0,2]]*np.array([.625,1.25])+[0.,1.]
    if np.max(np.abs(stock[2][st]-expected))>.00008 or np.max(np.abs(uv[tops]-new))>.00008:
        raise ValueError("Wheeler materials use a different brick UV phase")
    sealed=resource.copy()
    sealed.merge_vertices(merge_norm=True,merge_tex=True)
    if not sealed.is_volume:
        raise ValueError("Wheeler paving must have a closed render and walkable skin")
    return [triangles,resource.vertex_normals[resource.faces],uv]


def samples(models,other):
    brick=models[BRICK]
    measured=SCAN["survey"]
    held=measured[measured[:,5]==EVIDENCE["held_strip"]]
    paths=SCAN["stations"].reshape(-1,2)
    threshold=SCAN["stations"][:,0,:]
    xy=np.vstack((held[:,:2],paths))
    values=mesh_heights(brick,xy)
    underlay=mesh_heights(other,xy)
    if not np.isfinite(values[:len(held)]).all():
        raise ValueError("Wheeler landing lost held survey coverage")
    tracks=values[len(held):].reshape(3,-1)
    obs=values[:len(held)]
    nearest=mesh_heights(brick,threshold)
    door=models[ARCH].vertices
    uv=wall_pose(door[:,[0,2]])
    center=(abs(uv[:,0])<1.46)&(uv[:,1]>.037)&(uv[:,1]<.083)
    sill=float(door[center,1].min())
    return {"held_probes":len(held),"held_mae_m":float(np.mean(abs(obs-held[:,2]))),
            "sill_m":sill,"paving_near_sill_m":nearest.tolist(),
            "largest_gap_m":float(abs(nearest-sill).max()),
            "most_submerged_paving_m":float(np.nanmax(underlay-values)),
            "center_paths":tracks}


def validate(before,after):
    far=SCAN["sample_distances"]>=2.6
    p=before["center_paths"][:,far]
    q=after["center_paths"][:,far]
    if not np.array_equal(np.isfinite(p),np.isfinite(q)):
        raise ValueError("Wheeler approach coverage beyond the survey blend changed")
    maximum=float(np.nanmax(abs(p-q)))
    jump=float(np.nanmax(abs(np.diff(after["center_paths"],axis=1))))
    if (maximum>.0001 or jump>.075 or after["held_mae_m"]>.011 or after["largest_gap_m"]>.003 or
        before["held_mae_m"]<.035 or before["largest_gap_m"]<.23 or
        after["most_submerged_paving_m"]>0.):
        raise ValueError(f"Wheeler actual ground or threshold acceptance failed: {maximum=}, {jump=}, {after=}")
    return dict(outside_blend_max_change_m=maximum,
                outside_blend_paired_stations=int(np.isfinite(p).sum()),
                max_path_change_per_5cm_step_m=jump)


def patch(source,destination):
    source,destination=map(Path,(source,destination))
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Choose a separate Wheeler staged place output")
    if (scan_sha(AREA/"wheeler-readback.npz")!=EVIDENCE["readback_npz_sha256"] or
        scan_sha(Path(EVIDENCE["fit_source"]))!=EVIDENCE["fit_sha256"]):
        raise ValueError("Frozen Wheeler survey inputs differ")
    tree,nodes,manifest,meta,refs,old=geo_summary(source)
    before=samples(*stats(old))
    guarded={v[0]["node"]:v for v in old.values() if v[0]["node"] in SPECS}
    if set(guarded)!=set(SPECS):
        raise ValueError("Original Wheeler brick and center sill are required")
    replacements={}
    change_summary={}
    for name,(entry,blob,columns) in guarded.items():
        fingerprint,center,faces,moved=SPECS[name]
        if (sha256(blob).hexdigest()!=fingerprint or entry["faces"]!=faces or
            not np.allclose(entry["center"],center,atol=1e-6,rtol=0)):
            raise ValueError(f"Frozen Wheeler host geometry differs at {name}")
        new=archive_replacement(columns) if name==BRICK else adjusted_arch(name,columns)
        if bool(entry["walkable"])!=(name==BRICK) or entry.get("collisionProxy"):
            raise ValueError("Existing Wheeler pavement or visual role changed")
        key=entry["key"]
        packed=new.copy()
        packed[0]=(new[0]-ORIGIN)/SCALE-entry["center"]
        fields=[(ary,"<f4" if i<3 else "u1") for i,ary in enumerate(packed)]
        raw,counts=pack_corners(fields)
        nodes["Geometry"].remove(refs[key])
        put_bytes(nodes["Geometry"],key,raw)
        meta["triangles"]+=len(new[0])-entry["faces"]
        entry.update(faces=len(new[0]),counts=counts)
        change_summary[key]={"node":name,"source_sha256":fingerprint,
                             "result_sha256":sha256(raw).hexdigest(),"faces":len(new[0]),
                             "directly_moved_corners":moved}
        replacements[key]=new
    meta["sources"].append({"variant":"Wheeler south compact landing and center sill",
                            "historic_sill_inferred_from_survey":True,
                            "archive_landing_sha256":EVIDENCE["archive_tile_glb_sha256"],
                            "fit_sha256":EVIDENCE["fit_sha256"]})
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".wheeler-",suffix=".rbxlx",dir=destination.parent,delete=False) as tmp:
        pending=Path(tmp.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,refs
        actual=geo_summary(pending)[-1]
        for key,expected in replacements.items():
            _,packed,stored=actual[key]
            assert sha256(packed).hexdigest()==change_summary[key]["result_sha256"]
            np.testing.assert_allclose(stored[0],expected[0],rtol=0,atol=.000013)
        after=samples(*stats(actual))
        acceptance=validate(before,after)
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    summarize=lambda s:{k:v for k,v in s.items() if k!="center_paths"}
    return {"feature":"r7981332","source":str(source),"output":str(destination),"source_sill_offset_m":DROP,
            "changes":change_summary,"before":summarize(before),"after":summarize(after),
            "checks":acceptance,"survey_link":EVIDENCE["survey_url"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--receipt",type=Path,required=True)
    args=parser.parse_args()
    result=patch(args.source,args.output)
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
