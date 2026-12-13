"""Re-seat a short wood span at its measured V21 crossing grade."""
import argparse
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from shapely import Point
import trimesh

from benchmark_native import geometry_columns,load_place,once
from grade_native_crossings import local_meshes
from native_davis_west import payload,read_payload
from screen_crossings import BASE,HERE,FLIGHTS,mapctx
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

NODE="r02_c03_wood_8"
PID=109187411
DONOR="r03_c01_grinnell_w234529359_wood_9001"
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
SCALE=.28
SOURCE_SHA="4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b"
DECK_SHA="24178bce12846a137ed17b0e29632ec8522b28081c0fcc49a1138b88146b9d30"


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def mesh(xyz):
    v=xyz.reshape(-1,3)
    return trimesh.Trimesh(v,np.arange(len(v)).reshape(-1,3),process=False)


def nearby_axes(path,s):
    start=np.asarray(path.interpolate(max(0,s-.07)).coords[0])
    end=np.asarray(path.interpolate(min(path.length,s+.07)).coords[0])
    axis=end-start
    axis/=np.linalg.norm(axis)
    return np.asarray(path.interpolate(s).coords[0]),axis[::-1]*[-1,1]


def lane_points(path,distances,offsets):
    return np.array([[x+offset*normal for x,normal in (nearby_axes(path,s) for s in distances)]
                    for offset in offsets])


def registered_fit(path):
    clouds=[np.load(HERE/f"{PID}-{flight}.npz")["cloud"] for flight in FLIGHTS]
    site=np.linspace(0,path.length,10)
    sample=lane_points(path,site,[-.5,0.,.5])
    expectations=[]
    for i,cloud in enumerate(clouds):
        tree=cKDTree(cloud[:,:2])
        elevations=[]
        for pts in sample.swapaxes(0,1):
            rows=np.unique(np.concatenate([tree.query_ball_point(q,.27 if i==0 else .50) for q in pts]).astype(int))
            values=cloud[rows,2]
            valid=values[(values>74.69)&(values<75.18)]
            elevations.append(float(np.median(valid)) if len(valid) else float("nan"))
        expectations.append(elevations)
    lines=np.array(expectations)
    if not np.isfinite(lines).all() or np.max(abs(lines[0]-lines[1]))>.16:
        raise ValueError("The two surveyed flights cannot establish the short bridge plane")
    # Fit 2021 using alternating stations, the older flight serves as a source check.
    slope,base=np.polyfit(site[::2],lines[0,::2],1)
    return slope,base,clouds


def choose_levels(path,host,walk,slope,offset):
    xyz=host.copy()
    flat=host[:,:,[0,2]].reshape(-1,2)
    stations=np.array([path.project(Point(q)) for q in flat]).reshape(xyz.shape[:2])
    y=host[:,:,1]
    lower=y<75.23
    expected_old_top=75.28+.01043*stations
    if np.max(abs(y+.18*lower-expected_old_top))>.019:
        raise ValueError("The original deck has a different cross section")
    contact=mesh_heights(walk,flat).reshape(xyz.shape[:2])
    approach=np.minimum(stations,path.length-stations)<.04
    if not np.isfinite(contact[approach]).all():
        raise ValueError("The native walking surface does not support the deck endpoints")
    level=slope*stations+offset
    if np.max(abs(contact[approach]-level[approach]))>.31:
        raise ValueError("Existing bank is too far from the measured plane for a short transition")
    # A measured crossfall at the existing bank tapers into the near-level timber span.
    weight=np.clip(np.minimum(stations/1.3,(path.length-stations)/1.15),0.,1.)
    support=np.where(np.isfinite(contact),contact+.004,level)
    xyz[:,:,1]=weight*level+(1-weight)*support-.18*lower
    return xyz,stations,np.array([offset,slope*path.length+offset])


def evidence_surface(path,clouds,ghost,new):
    reports=[]
    site=np.linspace(.27,path.length-.27,28)
    coords=lane_points(path,site,[-.56,0.,.56]).reshape(-1,2)
    for i,cloud in enumerate(clouds):
        y0=mesh_heights(ghost,coords)
        y1=mesh_heights(new,coords)
        tree=cKDTree(cloud[:,:2])
        held=[]
        for q in coords:
            z=cloud[tree.query_ball_point(q,.25 if i==0 else .42),2]
            z=z[(z>74.77)&(z<75.13)]
            held.append(float(np.median(z)) if len(z) else float("nan"))
        correct=np.asarray(held)
        valid=np.isfinite(correct)&np.isfinite(y0)&np.isfinite(y1)
        if int(valid.sum())<26:
            raise ValueError("The retained comparison lost independent creek observations")
        cases=abs(y0[valid]-correct[valid]),abs(y1[valid]-correct[valid])
        if cases[1].mean()>=.4*cases[0].mean() or cases[1].mean()>.12:
            raise ValueError("The visible deck does not improve its 2021 and 2018 fit")
        reports.append({"flight":FLIGHTS[i],"compared_controls":int(valid.sum()),
                        "before_mae_m":float(cases[0].mean()),"after_mae_m":float(cases[1].mean())})
    return reports


def clearance(data,xy,y):
    low,high=xy.min(axis=0)-.3,xy.max(axis=0)+.3
    approach=np.c_[xy[:,0],y+.055,xy[:,1]]
    aims=np.tile([0.,1.,0.],(len(xy),1))
    for r in data[0]["meshes"]:
        n=r["node"]
        if not n.removeprefix("Collision-").startswith(("r02_c03_","r02_c02_")):
            continue
        if n==NODE or not (r.get("collisionProxy") or "_building" in n or "trunk" in n):
            continue
        raw=(geometry_columns(r,data[2][r["key"]])[0].astype(float)+r["center"])*SCALE+ORIGIN
        span=raw[:,:,[0,2]]
        if not ((span.min(axis=(0,1))<=high)&(span.max(axis=(0,1))>=low)).all():
            continue
        shape=mesh(raw)
        if r.get("walkable") and "building" in n:
            shape.merge_vertices()
            if shape.is_watertight and shape.contains(approach).any():
                raise ValueError("Native collider contains the restored walk")
        vertices,keys,_=shape.ray.intersects_location(approach,aims,multiple_hits=True)
        if len(keys) and np.min(vertices[:,1]-y[keys])<2.15:
            raise ValueError(f"Preserved {n} surfaces lower the restored headroom below 2.15m")


def patch(source,destination):
    if destination.exists() or digest(source)!=SOURCE_SHA:
        raise FileExistsError("Use the exact issued V21 place with a fresh output")
    _, index=mapctx()
    path,row=index[PID]
    if row["tags"].get("surface")!="wood":
        raise ValueError("The source route surface has changed")
    base=load_place(source)
    by_name={r["node"]:r for r in base[0]["meshes"]}
    old=by_name[NODE]
    old_blob=base[2][old["key"]]
    if old.get("walkable") or old["faces"]!=32 or sha256(old_blob).hexdigest()!=DECK_SHA:
        raise ValueError("Expected the original 32 triangle noncolliding deck")
    old_positions,*_=geometry_columns(old,old_blob)
    xyz=(old_positions.astype(float)+old["center"])*SCALE+ORIGIN
    m=np.array(path.interpolate(.5,normalized=True).coords[0])
    nearby=local_meshes(BASE,m,path.length/2+10,packed=base)
    slope,d,clouds=registered_fit(path)
    repaired,stations,ties=choose_levels(path,xyz,nearby["walking"],slope,d)
    body=mesh(repaired)
    if abs(body.volume)<.9:
        raise ValueError("Reconstructed deck underside or approach alignment changed")
    old_body=mesh(xyz)
    uv=np.stack((stations/.76,1-(xyz[:,:,2]-m[1])/2.4),axis=-1)
    new_n=np.repeat(body.face_normals[:,None,:],3,axis=1)
    view=(repaired-ORIGIN)/SCALE
    center=(view.min(axis=(0,1))+view.max(axis=(0,1)))/2
    blob,counts=pack_corners(((view-center,"<f4"),(new_n,"<f4"),(uv,"<f4")))
    revised={**old,"center":center.tolist(),"counts":counts,"walkable":True,"maps":by_name[DONOR]["maps"]}
    tree=ET.parse(source)
    storage=payload(tree.getroot())
    manifest,meta,*_=read_payload(storage)
    arrays=storage["Geometry"]
    holder=next(e for e in arrays if e.findtext('Properties/string[@name="Name"]')==old["key"])
    arrays.remove(holder)
    put_bytes(arrays,old["key"],blob)
    meta["meshes"]=[revised if r["node"]==NODE else r for r in meta["meshes"]]
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".west-creek-",suffix=".rbxlx",dir=HERE,delete=False) as f:
        tmp=Path(f.name)
    try:
        tree.write(tmp,encoding="utf-8",xml_declaration=True)
        del tree,storage,arrays
        reloaded=load_place(tmp)
        out,_,new_blobs,*_=reloaded
        rec=next(r for r in out["meshes"] if r["node"]==NODE)
        if rec!=revised or not rec.get("walkable"):
            raise ValueError("The rebuilt deck does not have its tested native collision")
        if any(r!=a for r,a in zip(base[0]["meshes"],out["meshes"],strict=True) if r["node"]!=NODE):
            raise ValueError("An unscoped mesh record moved in the native copy")
        if (any(data!=new_blobs[k] for k,data in base[2].items() if k!=old["key"]) or
            base[1]!=reloaded[1] or base[3:]!=reloaded[3:]):
            raise ValueError("A preserved place chunk differs from exact V21")
        world=(geometry_columns(rec,new_blobs[old["key"]])[0]+rec["center"])*SCALE+ORIGIN
        np.testing.assert_allclose(world[:,:,[0,2]],xyz[:,:,[0,2]],rtol=0,atol=.000004)
        rebuilt=mesh(world)
        check=evidence_surface(path,clouds,old_body,rebuilt)
        points=lane_points(path,np.linspace(0,path.length,151),[-.56,-.28,0.,.28,.56])
        clip=points.reshape(-1,2)
        floor=np.fmax(mesh_heights(nearby["walking"],clip),mesh_heights(rebuilt,clip))
        if not np.isfinite(floor).all():
            raise ValueError("The native wood route has an unsupported approach")
        rise=float(np.max(abs(np.diff(floor.reshape(5,-1),axis=1))))
        if rise>.095:
            raise ValueError(f"The two bank transitions exceed the maximum adjacent rise {rise}")
        clearance(reloaded,clip,floor)
        os.link(tmp,destination)
    finally:
        tmp.unlink(missing_ok=True)
    return {"source":str(source.resolve()),"source_sha":SOURCE_SHA,"output":str(destination.resolve()),
            "output_sha":digest(destination),"native_node":NODE,"true_way":f"w{PID}",
            "crossing_length_m":path.length,"packed_walk_probe_count":len(clip),"max_adjacent_rise_m":rise,
            "obstructions_below_2_15m":0,"preserved_deck_outline":True,"measured_deck_levels_m":ties.tolist(),
            "two_flight_fit":check,"scope_note":"Native floor, material and collision only. No change to existing creek mesh, ground or real approach roads. Timber rail details are unverified."}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=once(BASE))
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    resolved=patch(args.source,args.output)
    spec={"baseline":resolved["source"],"patch":resolved["output"],"patch_sha256":resolved["output_sha"],
          "key":"west-creek-surveyed-deck-109187411","nodes":"^"+NODE+"$"}
    (HERE/"west-creek-deck-grade.json").write_text(json.dumps(resolved,indent=2)+"\n")
    (HERE/"merge-spec.json").write_text(json.dumps(spec,indent=2)+"\n")
    print(json.dumps(resolved,indent=2))
