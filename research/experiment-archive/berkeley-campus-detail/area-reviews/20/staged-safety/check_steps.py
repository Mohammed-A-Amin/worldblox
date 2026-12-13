import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import children_by_name, geometry_columns, once
from native_davis_west import payload, read_mesh_blob, read_payload
from worldblox.experiment import mesh_heights
import trimesh

HERE=Path(__file__).resolve().parent
SPEC=json.loads((HERE.parent/"bancroft-terrain-cut.json").read_text())
TRANS=SPEC["transform"]
SCOPE=SPEC["scope"]
GROUND=SCOPE["ground_node"]
TREAD=SCOPE["concrete_node"]
PAVING="r04_c09_asphalt_0"
ORIGIN=np.array(TRANS["origin_east_up_south_m"])
ORIGO=np.array(TRANS["start_east_south_m"])
AXES=np.array([TRANS["longitudinal_axis_east_south"],TRANS["transverse_axis_east_south"]])
SCALE=TRANS["meters_per_stud"]
LENGTH=SCOPE["station_bounds_m"][1]
WIDTH=SCOPE["half_width_m"]
OUTER=WIDTH+SCOPE["lateral_feather_m"]
ROWS=np.asarray(SPEC["probe_rows"])


def packed(place):
    tree=ET.parse(place)
    nodes=payload(tree.getroot())
    manifest,meta,_,_,_=read_payload(nodes)
    if meta["metersPerStud"]!=SCALE:
        raise ValueError("Packed terrain scale changed")
    refs=children_by_name(nodes["Geometry"])
    targets={name:[] for name in (GROUND,TREAD,PAVING)}
    for entry in meta["meshes"]:
        owner=entry["node"]
        if owner=="r04_c09_concrete_2":
            owner=TREAD
        if owner not in targets:
            continue
        blob=read_mesh_blob(refs[entry["key"]],entry["key"])
        columns=geometry_columns(entry,blob)
        columns[0]=(columns[0].astype(np.float64)+entry["center"])*SCALE+ORIGIN
        targets[owner].append((entry,blob,columns))
    return tree,nodes,manifest,meta,refs,targets


def near(tri,margin=2.0):
    xy=(tri[:,:,[0,2]]-ORIGO)@AXES.T
    return ((xy.max(axis=1)>=(-margin,-OUTER-margin))&
            (xy.min(axis=1)<=(LENGTH+margin,OUTER+margin))).all(axis=1)


def surf(targets,node):
    tris=np.concatenate([row[2][0][near(row[2][0])] for row in targets[node]])
    return trimesh.Trimesh(vertices=tris.reshape(-1,3),
                           faces=np.arange(tris.size//3).reshape(-1,3),process=False)


def proj(stations, lanes):
    p=np.column_stack((stations,lanes))
    return p@AXES+ORIGO


def controls():
    st=np.array([-.22,-.15,-.05,0,LENGTH,LENGTH+.05,LENGTH+.15,LENGTH+.22])
    endpoints=proj(np.repeat(st,7),np.tile(np.linspace(-WIDTH*.88,WIDTH*.88,7),len(st)))
    s=np.linspace(0,LENGTH,51)
    shoulders=proj(np.repeat(s,4),np.tile([-OUTER-.02,-OUTER,OUTER,OUTER+.02],len(s)))
    return np.concatenate((endpoints,shoulders))


def near_boundary_heights(surface, xy):
    exact = mesh_heights(surface,xy)
    missing = np.flatnonzero(~np.isfinite(exact))
    if len(missing):
        # Pack stores float32 coordinates; bound a seam by its immediate four sides.
        offsets = np.array([[-1,0],[1,0],[0,-1],[0,1]])*.00005
        neighbors=mesh_heights(surface,(xy[missing,None]+offsets).reshape(-1,2)).reshape(-1,4)
        if not np.isfinite(neighbors).all() or (np.ptp(neighbors,axis=1)>.0002).any():
            raise ValueError(f"A native ground seam exceeds 50 micrometres at control indices {missing.tolist()}")
        exact[missing]=neighbors.mean(axis=1)
    return exact,len(missing)


def grade(targets):
    ground=surf(targets,GROUND)
    tread=surf(targets,TREAD)
    pavement=surf(targets,PAVING)
    source=mesh_heights(tread,ROWS[:,:2])
    old=mesh_heights(ground,ROWS[:,:2])
    residual=old-source
    if not np.isfinite(residual).all() or np.max(abs(source-ROWS[:,4]))>.002:
        raise ValueError("The frozen packed Bancroft tread positions changed")
    g,rounded_boundary=near_boundary_heights(ground,controls())
    p=mesh_heights(pavement,controls())
    t=mesh_heights(tread,controls())
    return dict(probes=len(residual),buried_count=int((residual>.01).sum()),
                maximum_intrusion_m=float(residual.max()),
                maximum_tread_delta_m=float(abs(source-ROWS[:,4]).max()),
                near_boundary_rounding_controls=rounded_boundary,
                ground=old, control_terrain=g, control_walk=np.fmax.reduce([g,p,t]))


if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else once(HERE.parents[2]/"ground-photo-campus-v7-verified")
    *_,targets=packed(path)
    before=grade(targets)
    masks=[]
    for info,blob,columns in targets[GROUND]:
        xyz=columns[0]
        selected=near(xyz,.001)
        if selected.any():
            masks.append(dict(chunk=info["key"],near_faces=int(selected.sum()),original_faces=info["faces"],
                              byte_hash=hashlib.sha256(blob).hexdigest(),
                              in_area20_frozen_receipt=hashlib.sha256(blob).hexdigest() in SPEC["source_mesh_chunk_sha256"][GROUND]))
    output={key:value for key,value in before.items() if not isinstance(value,np.ndarray)}
    output["touch_scope"]=masks
    (HERE/"v7-before.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))
