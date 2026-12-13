"""Measure compatibility of the two registered Evans window patches with the native shell."""

from hashlib import sha256, sha1
import json
from pathlib import Path

import numpy as np
import trimesh

from benchmark_native import geometry_columns, load_place, once
from trial import frame
from worldblox.experiment import mesh_heights


ROOT=Path("build")
HERE=Path(__file__).resolve().parent
NATIVE=ROOT/"berkeley-campus-detail/ground-photo-final"
ARCHIVE=ROOT/"berkeley-campus-evans-paired"
TARGET="r01_c05_r6411209_0_0_0_building"
PLANS={
    "south":(3,ROOT/"evans-photo-v2/windows.json",ROOT/"evans-photo/tower.jpg","r01_c05_evans_registered_windows"),
    "west":(2,ROOT/"evans-west-paired-recovery/windows.json",ROOT/"evans-west-photo/candidate-5.jpg","r01_c05_evans_west_windows"),
}


def as_triangles(triangles):
    vertices, indices=np.unique(triangles.reshape(-1,3),axis=0,return_inverse=True)
    return trimesh.Trimesh(vertices,indices.reshape(-1,3),process=False)


def packed_native(folder):
    origin=np.array(json.loads((folder/"Rebuilt/geometry/manifest.json").read_bytes())["assembled_origin_east_up_south_m"])
    payload, modules, blobs, _, _=load_place(once(folder))
    bodies={}
    for key in payload["meshes"]:
        name=key["node"]
        if TARGET not in name:
            continue
        xyz=geometry_columns(key,blobs[key["key"]])[0]
        world=(xyz+key["center"])*payload["metersPerStud"]+origin
        bodies.setdefault(name,[]).append(as_triangles(world))
    meshes={name:trimesh.util.concatenate(group) for name,group in bodies.items()}
    placement=[entry for entry in modules["modules"] if "r6411209" in entry.get("wall","")]
    return meshes,placement


def old_archive(folder):
    meta=json.loads((folder/"manifest.json").read_bytes())
    tile=next(t for t in meta["tiles"] if t["id"]=="r01_c05")
    origin=np.array(meta["assembled_origin_east_up_south_m"])+tile["translation_in_assembled_m"]
    scene=trimesh.load_scene(folder/tile["glb"],process=False)
    bodies={}
    for node in scene.graph.nodes_geometry:
        if "r6411209" not in node and "evans_" not in node:
            continue
        mat,key=scene.graph[node]
        bodies[node]=scene.geometry[key].copy().apply_transform(mat).apply_translation(origin)
    return bodies


def profile(mesh, xz):
    return mesh_heights(mesh,xz)


def observed(mesh, raw, windows):
    points=np.array([[(row["left"]+row["right"])/2,(row["low"]+row["high"])/2] for row in windows])
    out=[]
    for mesh in mesh:
        out.append(profile(mesh,points))
    return out


def named_rows(meshes, wall, queries):
    return {name:profile(obj.copy().apply_transform(frame(wall)), queries) for name,obj in meshes.items()}


def summarize(values):
    finite=values[np.isfinite(values)]
    return [float(v) for v in np.quantile(finite,[0,.1,.5,.9,1])] if len(finite) else []


def data_for_views():
    for name,(num,data_path,photo,node) in PLANS.items():
        data=json.loads(data_path.read_bytes())
        if sha1(photo.read_bytes()).hexdigest()!=data["camera"]["source_sha1"]:
            raise ValueError(f"Image identity mismatch at {photo}")
        raw={i:np.load(ROOT/f"facade-strips/evans-{i}-{num}.npz") for i in (0,1)}
        yield name,num,data,raw,data_path,photo,node


def main():
    native, placements=packed_native(NATIVE)
    archive=old_archive(ARCHIVE)
    tests={}
    for name,num,data,raw,data_path,photo,node in data_for_views():
        wall=raw[0]
        windows=data["windows"]
        points=np.array([[(win["left"]+win["right"])/2,(win["low"]+win["high"])/2] for win in windows])
        depths=np.array([win["depth"] for win in windows])
        new_depth=named_rows(native,wall,points)
        archived_depth=named_rows(archive,wall,points)
        older=raw[1]
        mask=(older["z"]>=110)&(older["z"]<=144)
        check=np.c_[older["st"][mask],older["z"][mask]]
        obs=older["side"][mask]
        native_obs=named_rows(native,wall,check)
        archive_obs=named_rows(archive,wall,check)
        visuals=[value for key,value in native_obs.items() if not key.startswith("Collision-")]
        old=[value for key,value in archive_obs.items() if key.endswith("_building") or key==node]
        baseline=np.fmax.reduce(visuals)
        candidate=np.fmax.reduce(old)
        okay=np.isfinite(baseline)&np.isfinite(candidate)
        cases=[]
        for bay in range(len(data["bays"])):
            select=np.array([w["bay"]==bay for w in windows])
            if not select.any():
                continue
            cases.append({"bay":bay,"count":int(select.sum()),"fit_depth_m":float(depths[select][0]),
                          "native_planar_residuals_m":{key:summarize(values[select]-depths[select]) for key,values in new_depth.items()}})
        tests[name]={"wall":num,"windows":len(windows),"photo_sha1":sha1(photo.read_bytes()).hexdigest(),
                     "detection_sha256":sha256(data_path.read_bytes()).hexdigest(),
                     "old_glb_pane_at_centers_m":{key:summarize(values-depths) for key,values in archived_depth.items()},
                     "native_at_centers_m":{key:summarize(values-depths) for key,values in new_depth.items()},
                     "native_supported_counts":{key:int(np.isfinite(values).sum()) for key,values in new_depth.items()},
                     "bay_analysis":cases,"historical_pairs":int(okay.sum()),
                     "native_older_depth_mae_m":float(abs(baseline[okay]-obs[okay]).mean()),
                     "old_asset_older_depth_mae_m":float(abs(candidate[okay]-obs[okay]).mean())}
    out={"native":str(NATIVE),"archive":str(ARCHIVE),
         "native_geometry":{name:dict(bounds=body.bounds.tolist(),faces=len(body.faces),is_volume=body.is_volume)
                            for name,body in native.items()},
         "archive_geometry":{name:dict(bounds=body.bounds.tolist(),faces=len(body.faces),is_volume=body.is_volume)
                             for name,body in archive.items()},
         "generic_placement_count":len(placements),"comparisons":tests}
    (HERE/"compatibility.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
