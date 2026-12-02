"""Fit a sidewalk-visible wall below the preserved roof outline in an isolated export."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

from export_grade import HERE, load, position
from worldblox.campus_building_grade import feature_nodes
from worldblox.export import write_json
from worldblox.verify import verify

sys.path.append(str(HERE.parent / "roof-residuals"))
from assembly import RoofAssembly


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def propose(manifest, scene):
    fits = load(HERE / "primary_lidar-planes.json")["results"]
    edges = load(Path("build/wall-observability/edges.json"))["features"]
    features = {f["id"]: f for f in manifest["features"]}
    nodes = feature_nodes(scene, manifest["features"], None)
    for key, edge in edges.items():
        p = fits[key]
        if p["status"] != "measured" or edge["family"] != "ordinary" or len(edge["members"]) != 1:
            continue
        fid = edge["members"][0]
        feature = features[fid]
        if (feature["clipped_at_selection"] or len(feature["pieces"]) != 1 or
                len(nodes[fid]) != 1 or not nodes[fid][0].endswith("_building")):
            continue
        if any(feature["pieces"][0].get(k) for k in ("pedestrian_passages", "open_canopy", "mapped_doors", "mapped_access_points")):
            continue
        supported = len({s for s, h in p["occupied_1m_along_absolute_navd88"]})
        length = edge["length_m"]
        ends = position(p, np.array([0., length]))
        if (max(ends) < -.4 and min(ends) > -1.75 and p["normal_p90_m"] < .1 and
                supported > .85*(length-4) and np.ptp(p["height_support_m"]) >= 3):
            yield key, edge, p, nodes[fid][0]


def fit_wall(mesh, origin, edge, plane):
    pts = mesh.vertices
    faces = mesh.faces
    if not mesh.is_volume or mesh.visual.kind != "vertex":
        return None
    roof = mesh.face_normals[:, 1] > 1e-5
    horiz = pts[:, [0, 2]] + origin[[0, 2]] - edge["start"]
    s = horiz @ edge["axis"]
    n = horiz @ edge["outward"]
    eligible = (abs(n) < .10) & (s >= -.1) & (s <= edge["length_m"]+.1)
    if not eligible.any() or np.ptp(s[eligible]) < edge["length_m"]-.25:
        return None
    # Move all common vertices on the measured face, including the floor and
    # adjacent wall ends. Keep every original top triangle and its colours.
    movable = eligible & np.isin(np.arange(len(pts)), faces[~roof])
    moved = np.flatnonzero(movable)
    index = np.arange(len(pts))
    index[moved] = len(pts) + np.arange(len(moved))
    shifted = pts[moved].copy()
    shifted[:, [0,2]] += (position(plane, s[moved])-n[moved])[:, None] * edge["outward"]
    roofverts = np.unique(faces[roof])
    rim = moved[np.isin(moved, roofverts)]
    if not len(rim):
        return None
    shifted[index[rim]-len(pts),1] -= .18
    lip = pts[rim].copy()
    lip[:, 1] -= .18
    lip_index = np.arange(len(pts))
    lip_index[rim] = len(pts)+len(moved)+np.arange(len(rim))
    ring = faces[roof][:, [0,1,1,2,2,0]].reshape(-1,2)
    _, inv, counts = np.unique(np.sort(ring,axis=1), axis=0, return_inverse=True, return_counts=True)
    new_faces = [*faces[roof], *index[faces[~roof]]]
    original = np.arange(len(pts))
    for a,b in ring[counts[inv]==1]:
        if not (movable[a] or movable[b]):
            continue
        for upper, lower in ((original,lip_index),(lip_index,index)):
            for tri in ([upper[b],upper[a],lower[a]], [upper[b],lower[a],lower[b]]):
                if len(set(tri)) == 3:
                    new_faces.append(tri)
    colors = mesh.visual.vertex_colors
    out = trimesh.Trimesh(np.vstack((pts,shifted,lip)),np.asarray(new_faces),
                          vertex_colors=np.vstack((colors,colors[moved],colors[rim])),process=False)
    out.remove_unreferenced_vertices()
    if (not out.is_volume or out.body_count != mesh.body_count or
        min(out.area_faces)<1e-9 or out.volume >= mesh.volume):
        return None
    return out


def set_mesh(assembly, name, mesh):
    g = assembly.tree["meshes"][assembly.nodes[name]["mesh"]]
    prim, = g["primitives"]
    assert set(prim["attributes"]) == {"POSITION","COLOR_0"}
    assembly._append_vec3(prim, "POSITION", mesh.vertices)
    for array, dst, key, target, kind, typ in [
        (mesh.visual.vertex_colors.astype('u1'), prim["attributes"], "COLOR_0",34962,5121,"VEC4"),
        (mesh.faces.astype('<u4').reshape(-1),prim,"indices",34963,5125,"SCALAR")
    ]:
        view = len(assembly.tree["bufferViews"])
        assembly.tree["bufferViews"].append({"buffer":0,"byteOffset":len(assembly.binary),
                                           "byteLength":array.nbytes,"target":target})
        assembly.binary.extend(array.tobytes())
        dst[key]=len(assembly.tree["accessors"])
        accessor={"bufferView":view,"componentType":kind,"type":typ,"count":len(array)}
        if key == "COLOR_0":
            accessor["normalized"]=True
        assembly.tree["accessors"].append(accessor)


def run(source, out):
    manifest=load(source/"manifest.json")
    assert digest(source/"campus.glb")==manifest["assembly_sha256"]
    scene=trimesh.load_scene(source/"campus.glb",process=False)
    changed, report = {}, {}
    proposals=list(propose(manifest,scene))
    for key,edge,plane,name in sorted(proposals, key=lambda x:(-x[1]["length_m"],x[0])):
        if name in changed:
            continue
        transform,geom=scene.graph[name]
        assert np.allclose(transform[:3,:3],np.eye(3))
        origin=np.asarray(manifest["assembled_origin_east_up_south_m"])+transform[:3,3]
        trial=fit_wall(scene.geometry[geom],origin,edge,plane)
        if trial is not None:
            changed[name]=trial
            report[key]={"node":name,"feature":edge["members"][0],"inset_m":-plane["offset_m"],
                         "roof_lip_m_assumed":.18}
    assert changed
    out.mkdir(exist_ok=True,parents=True)
    (out/"tiles").mkdir(exist_ok=True)
    for item in ("terrain","place_tiles.luau","scale-28m.glb"):
        if not (out/item).exists():
            (out/item).symlink_to((source/item).resolve(),target_is_directory=(source/item).is_dir())
    raw=RoofAssembly((source/"campus.glb").read_bytes())
    for name,mesh in changed.items():
        set_mesh(raw,name,mesh)
    raw.write(out/"campus.glb")
    for tile in manifest["tiles"]:
        loc=Path(tile["glb"])
        mods={k:v for k,v in changed.items() if k.startswith(tile["id"]+"_")}
        if mods:
            assembly=RoofAssembly((source/loc).read_bytes())
            for k,v in mods.items():
                set_mesh(assembly,k,v)
            assembly.write(out/loc)
            tile["sha256"]=digest(out/loc)
            tile["triangles"] += sum(len(v.faces)-len(scene.geometry[scene.graph[k][1]].faces) for k,v in mods.items())
        elif not (out/loc).exists():
            (out/loc).symlink_to((source/loc).resolve())
    manifest["assembly_sha256"]=digest(out/"campus.glb")
    manifest["assembly_bytes"]=(out/"campus.glb").stat().st_size
    write_json(out/"manifest.json",manifest)
    write_json(out/"construction.json",{"proposed":len(proposals),"accepted":report})
    quality = load(source / "quality.json")
    emitted = trimesh.load_scene(out / "campus.glb", process=False)
    counts = [len(mesh.faces) for mesh in emitted.geometry.values()]
    quality.update(triangles=sum(counts), largest_mesh_triangles=max(counts),
                   mesh_count=len(counts), measured_wall_setbacks=len(changed))
    assert quality["triangles"] == sum(t["triangles"] for t in manifest["tiles"])
    sources = load(source / "sources.json")
    edge_path = Path("build/wall-observability/edges.json")
    plane_path = HERE / "primary_lidar-planes.json"
    edge_input, planes = load(edge_path), load(plane_path)
    assert edge_input["map"] == sources["map"]["responses_sha256"]
    assert edge_input["flights"]["primary_lidar"] == planes["source"]
    assert planes["grid"] == manifest["bounds_wsen"]
    sources["wall_setbacks"] = {
        "base_assembly_sha256": digest(source / "campus.glb"),
        "primary_flight": planes["source"], "plane_program_sha256": planes["program_sha256"],
        "eligible_boundaries_sha256": digest(edge_path), "primary_plane_fits_sha256": digest(plane_path),
        "geometry_program_sha256": digest(Path(__file__)), "construction_receipt": "construction.json",
        "assumed_fascia_thickness_m": .18,
    }
    for filename, document in (("quality.json",quality), ("sources.json",sources)):
        # Atomically replace the directory entry, including old trial symlinks.
        temporary = out / ("." + filename + ".tmp")
        write_json(temporary, document)
        temporary.replace(out / filename)
    verify(out)
    print(json.dumps(report))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.source,args.out)
