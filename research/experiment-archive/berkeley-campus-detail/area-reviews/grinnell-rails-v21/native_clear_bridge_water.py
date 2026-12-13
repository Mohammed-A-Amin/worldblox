"""Resolve the water proxy's shallow intersection with the surveyed timber deck."""
import json
import re
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
import shapely

from benchmark_native import load_place,geometry_columns,once
from native_davis_west import payload,read_payload
from native_west_creek_deck import BASE,HERE,ORIGIN,SCALE,NODE,digest,lane_points,mapctx,PID,mesh
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

WATER="r02_c03_water_7"
DECK_MESH="west-creek-deck-v21.rbxlx"


def column_data(row,loaded):
    return [(col.astype(float)+row["center"])*SCALE+ORIGIN if i==0 else col
            for i,col in enumerate(geometry_columns(row,loaded[2][row["key"]]))]


def film(loaded,host,deck):
    old=column_data(host,loaded)
    deck_tri=column_data(deck,loaded)[0]
    upper=mesh(deck_tri)
    deck_proj=shapely.union_all([p for p in shapely.polygons(deck_tri[:,:,[0,2]]) if p.area>1e-8],grid_size=.0000001)
    p=mapctx()[1][PID][0]
    samples=lane_points(p,np.linspace(0,p.length,241),np.linspace(-.82,.82,13))
    xy=samples.reshape(-1,2)
    old_water=mesh_heights(mesh(old[0]),xy)
    flat=mesh_heights(upper,xy)
    wet=np.isfinite(old_water)&np.isfinite(flat)
    violations=wet&(old_water>flat-.028)
    if not (2<=violations.sum()<=45):
        raise ValueError("Expected a narrow surface penetration across the deck")
    cluster=shapely.MultiPoint(xy[violations])
    work=cluster.buffer(.255).intersection(deck_proj.buffer(.13))
    boxx=work.bounds
    xs=np.linspace(boxx[0],boxx[2],12)
    zs=np.linspace(boxx[1],boxx[3],12)
    tests=shapely.box(np.repeat(xs[:-1],len(zs)-1),np.tile(zs[:-1],len(xs)-1),
                      np.repeat(xs[1:],len(zs)-1),np.tile(zs[1:],len(xs)-1))
    altered=0
    saved=[]
    all_rows=[[] for _ in old]
    for i,source in enumerate(shapely.polygons(old[0][:,:,[0,2]])):
        if source.area<1e-12 or not source.intersects(work) or source.intersection(work).area<1e-12:
            for j in range(len(old)):
                all_rows[j].append(old[j][i:i+1])
            saved.append(i)
            continue
        altered+=1
        inside=np.asarray([sh for sh in shapely.get_parts(shapely.intersection(tests,source.intersection(work)))
                           if sh.geom_type=="Polygon" and sh.area>1e-10])
        outside=[sh for sh in shapely.get_parts(source.difference(work)) if sh.geom_type=="Polygon" and sh.area>1e-10]
        next_poly=shapely.get_parts(shapely.constrained_delaunay_triangles([*inside,*outside]))
        a,b,c=np.asarray(source.exterior.coords)[:3]
        clockwise=np.linalg.det(np.stack([b-a,c-a]))<0
        next_poly=shapely.orient_polygons(next_poly,exterior_cw=clockwise)
        cross=shapely.get_coordinates(next_poly).reshape(-1,4,2)[:,:3]
        bas=np.linalg.solve(np.stack((b-a,c-a),axis=-1),(cross-a).reshape(-1,2).T).T
        weights=np.c_[1-bas.sum(axis=1),bas].reshape(*cross.shape[:2],3)
        attrs=[weights@col[i] for col in old]
        v=attrs[0]
        pts=v[:,:,[0,2]].reshape(-1,2)
        y=v[:,:,1].reshape(-1)
        expected=mesh_heights(upper,pts)
        distance=shapely.distance(shapely.points(pts),work.boundary)
        in_work=shapely.contains_xy(work,pts[:,0],pts[:,1])
        nearby_deck=shapely.dwithin(shapely.points(pts),deck_proj,.105)
        existing=np.where(np.isfinite(expected),expected,np.median(flat[violations]))
        # Use the smallest depth necessary. No absolute water elevation is inferred.
        taper=np.clip(distance/.13,0,1)*in_work*nearby_deck
        y-=np.maximum(0,y-existing+.065)*taper
        v[:,:,1]=y.reshape(v.shape[:2])
        attrs[0]=v
        attrs[1]/=np.maximum(np.linalg.norm(attrs[1],axis=-1,keepdims=True),1e-9)
        attrs[3]=np.rint(attrs[3])
        for j in range(len(old)):
            all_rows[j].append(attrs[j])
    made=[np.concatenate(a) for a in all_rows]
    after=mesh_heights(mesh(made[0]),xy)
    if (np.isfinite(after[wet])==False).any():
        raise ValueError("Correcting the water proxy broke surface continuity")
    if (wet&(after>flat-.014)).sum()>.3*violations.sum():
        raise ValueError("The visible water clipping correction does not clear the deck")
    made[0]=(made[0]-ORIGIN)/SCALE-host["center"]
    packed,counts=pack_corners(zip(made,("<f4","<f4","<f4","u1"),strict=True))
    record={**host,"faces":len(made[0]),"counts":counts}
    note={"original_triangles_preserved":len(saved),"analysed_overlap_area_m2":float(work.area),
          "triangles_touched":altered,"water_deck_probes":int(wet.sum()),
          "near_deck_surface_probes_before":int(violations.sum()),
          "near_deck_surface_probes_after":int((wet&(after>flat-.014)).sum()),
          "water_height_basis":"Localized visual clearance below independently surveyed deck. No measured absolute water level."}
    return record,packed,note


def patch():
    baseline=once(BASE)
    source=HERE/DECK_MESH
    outpath=HERE/"west-creek-deck-and-water-v21.rbxlx"
    if outpath.exists():
        raise FileExistsError(outpath)
    frozen=load_place(source)
    old=next(e for e in frozen[0]["meshes"] if e["node"]==WATER)
    deck=next(e for e in frozen[0]["meshes"] if e["node"]==NODE)
    row,raw,proof=film(frozen,old,deck)
    tree=ET.parse(source)
    folders=payload(tree.getroot())
    manifest,meta,*_=read_payload(folders)
    array=folders["Geometry"]
    array.remove(next(e for e in array if e.findtext('Properties/string[@name="Name"]')==old["key"]))
    put_bytes(array,old["key"],raw)
    meta["meshes"]=[row if e["node"]==WATER else e for e in meta["meshes"]]
    meta["triangles"]=sum(e["faces"] for e in meta["meshes"])
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".west-creek-water-",suffix=".rbxlx",dir=HERE,delete=False) as f:
        tmp=Path(f.name)
    try:
        tree.write(tmp,encoding="utf-8",xml_declaration=True)
        del tree,folders,array
        actual=load_place(tmp)
        if actual[2][row["key"]]!=raw or actual[0]["meshes"]!=meta["meshes"]:
            raise ValueError("Water correction is not present in the serialized result")
        if (any(body!=actual[2][k] for k,body in frozen[2].items() if k!=old["key"])
            or any(a!=b for a,b in zip(actual[0]["meshes"],frozen[0]["meshes"],strict=True) if a["node"]!=WATER)
            or actual[1]!=frozen[1] or actual[3:]!=frozen[3:]):
            raise ValueError("A preserved mesh, texture, or runtime component changed in the water correction")
        os.link(tmp,outpath)
    finally:
        tmp.unlink(missing_ok=True)
    spec={"baseline":str(baseline.resolve()),"patch":str(outpath.resolve()),"patch_sha256":digest(outpath),
          "key":"west-creek-surveyed-deck-and-water-109187411","nodes":"^(?:"+re.escape(NODE)+"|"+re.escape(WATER)+")$"}
    (HERE/"merge-spec-with-water.json").write_text(json.dumps(spec,indent=2)+"\n")
    (HERE/"water-grade.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(json.dumps(proof,indent=2))


if __name__=="__main__":
    patch()
