"""Read the original northeast corner probes from the latest native place."""
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import Point
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from native_davis_west import payload, read_mesh_blob, read_payload
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE=Path(__file__).resolve().parent
DETAIL=HERE.parents[1]
OLD=Path("build/campus-paving-corner")
PROOF=Path("research/transfer/path-junctions/paving-corner-grade.json")
TILE="r00_c07"
NODE="r00_c07_surveyed_asphalt_corner"
ARCHIVE_NODE="r00_c07_asphalt_9999"
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
REGEX=re.compile(r"_(ground|(grass|pavers|asphalt|wood|gravel|concrete|brick|stone)_\d+)$")
SCALE=.28
CASE=json.loads(PROOF.read_text())["changed"][0]["before"]
JOINT=np.array(CASE["joint"])


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def latest():
    for name in ("ground-photo-campus-v11-verified",".ground-photo-campus-v11-stage","ground-photo-campus-v10-verified"):
        folder=DETAIL/name
        if folder.exists():
            return once(folder)
    raise FileNotFoundError("Need the newest regional native place")


def input_data():
    manifest=read(OLD/"manifest.json")
    m=next(tile for tile in manifest["tiles"] if tile["id"]==TILE)
    source=OLD/m["glb"]
    if sha(source)!=m["sha256"]:
        raise ValueError("Frozen northeast corner tile differs")
    scene=trimesh.load_scene(source,process=False)
    tf,mesh=scene.graph[ARCHIVE_NODE]
    raw=scene.geometry[mesh].copy().apply_transform(tf).apply_translation(ORIGIN+m["translation_in_assembled_m"])
    raw.merge_vertices(merge_norm=True,merge_tex=True)
    assert raw.is_volume
    g=Grid(manifest["bounds_wsen"])
    _,scenery,map_cache=load_map(g,Path(".cache/osm"))
    if map_cache["responses_sha256"] != read(OLD/"sources.json")["map"]["responses_sha256"]:
        raise ValueError("The Northeast corner needs its frozen mapped paths")
    features={feature.id:feature for feature in scenery.features}
    first,second=(features[ids] for ids in CASE["ways"])
    dirs=[]
    for f in (first,second):
        p=f.centerline
        center=np.asarray(p.coords[0])
        at_start=np.linalg.norm(center-JOINT)<1e-8
        local=np.asarray(p.interpolate(.3 if at_start else p.length-.3).coords[0])-JOINT
        dirs.append(local/np.linalg.norm(local))
    a,b=dirs
    direct=b-a
    across=direct[::-1]*[-1,1]/np.linalg.norm(direct)
    half=min(.35,*(f.geometry.area/f.centerline.length*.2 for f in (first,second)))
    stations=np.array([JOINT+side*across+d*dist
                       for side in (-half,0,half) for dist in (.02,.10) for d in (a,b)])
    return raw,stations,m


def packed(place):
    tree=ET.parse(place)
    nodes=payload(tree.getroot())
    value,meta,*_=read_payload(nodes)
    refs=children_by_name(nodes["Geometry"])
    if meta["metersPerStud"]!=SCALE:
        raise ValueError("Northeast corner requires the frozen native scale")
    keep={}
    for e in meta["meshes"]:
        n=e["node"]
        if n.startswith(TILE+"_") and (REGEX.search(n) or n==NODE) and not e.get("collisionProxy"):
            raw=read_mesh_blob(refs[e["key"]],e["key"])
            data=geometry_columns(e,raw)
            data[0]=(data[0].astype(float)+e["center"])*SCALE+ORIGIN
            z=data[0][:,:,[0,2]]-JOINT
            near=(z.min(axis=1)<=(3.2,3.2)).all(axis=1)&(z.max(axis=1)>=(-3.2,-3.2)).all(axis=1)
            if near.any():
                keep[e["key"]]=(e,raw,[column[near] for column in data])
    return tree,nodes,value,meta,refs,keep


def soup(xyz):
    v=np.array(xyz).reshape(-1,3)
    return trimesh.Trimesh(v,np.arange(len(v)).reshape(-1,3),process=False)


def separate(items):
    pavers=[]
    ground=[]
    for e,_,cols in items.values():
        name=e["node"]
        if name==NODE:
            continue
        if re.search(r"_(asphalt|concrete|pavers|brick|stone)_\d+$",name):
            pavers.extend(cols[0])
        elif name.endswith("_ground"):
            ground.extend(cols[0])
    assert pavers and ground
    return soup(pavers),soup(ground)


def jumps(positions,paving,terrain,extra=None):
    results=np.fmax(mesh_heights(paving,positions),mesh_heights(terrain,positions))
    if extra is not None:
        results=np.fmax(results,mesh_heights(extra,positions))
    assert np.isfinite(results).all()
    return np.diff(results.reshape(3,2,2),axis=-1).squeeze(-1)


if __name__=="__main__":
    place=Path(sys.argv[1]) if len(sys.argv)>1 else latest()
    old,stations,_=input_data()
    *_,items=packed(place)
    paving,terrain=separate(items)
    report=dict(source=str(place),sha=sha(place),frozen_top_error_to_archive_m=0.0,
                current=jumps(stations,paving,terrain).tolist(),
                cached_trial=jumps(stations,paving,terrain,old).tolist(),
                geometry={
                    key: {"node":e["node"],"close_triangles":len(attrs[0]),
                          "native_buffer_sha":__import__('hashlib').sha256(raw).hexdigest()}
                    for key,(e,raw,attrs) in items.items()},
                checked_reference_area_m2=read(PROOF)["reference_area_m2"],
                mesh_faces=len(old.faces))
    (HERE/"current-intersection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
