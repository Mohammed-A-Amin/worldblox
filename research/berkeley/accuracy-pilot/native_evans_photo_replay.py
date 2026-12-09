"""Replay Evans Hall's surveyed photo windows on the native wall finish only."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.architectural_materials import metric_uv
from worldblox.experiment import mesh_heights

HERE = Path(__file__).resolve().parent
CONTROLS = HERE / "native-evans-photo-controls.json"
FROZEN_MAP = HERE.parent / "p516-review.json"
HOST = "r01_c05_r6411209_0_0_0_building"
WALL = HOST+"-wall-finish"
ROOF = HOST+"-roof-finish"
COLLISION = "Collision-"+HOST
PATCH_PREFIX = "r01_c05_evans_photo_"
PROBE_TOLERANCE_M = .002


def triangles_mesh(triangles):
    points, indices = np.unique(triangles.reshape(-1,3), axis=0, return_inverse=True)
    return trimesh.Trimesh(points,indices.reshape(-1,3),process=False)


def read_archive(archive_directory, controls):
    tile = archive_directory / controls["archive_tile"]
    with tile.open("rb") as stream:
        digest = file_digest(stream,"sha256").hexdigest()
    if digest != controls["archive_sha256"]:
        raise ValueError(f"Evans needs the frozen P214 tile GLB: {tile}")
    origin = controls["archive_world_translation_m"]
    scene = trimesh.load_scene(tile,process=False)
    names = [HOST,*(view["archive_windows_node"] for view in controls["views"].values())]
    meshes = {}
    for node in names:
        pose,key = scene.graph[node]
        mesh = scene.geometry[key].copy().apply_transform(pose).apply_translation(origin)
        if not mesh.is_volume:
            raise ValueError(f"Evans archive does not contain a valid {node} solid")
        meshes[node] = mesh
    return meshes


def chop(points,axis,boundary):
    outer = points[:,axis]>boundary
    if outer.all():
        return points,np.empty((0,3))
    if not outer.any():
        return np.empty((0,3)),points
    above,below=[],[]
    for i in range(len(points)):
        prior=i-1
        a,b=points[prior],points[i]
        if outer[i]!=outer[prior]:
            edge=a+(b-a)*((boundary-a[axis])/(b[axis]-a[axis]))
            above.append(edge)
            below.append(edge)
        (above if outer[i] else below).append(b)
    return np.array(above),np.array(below)


def fan(points):
    return [[points[0],points[i],points[i+1]] for i in range(1,len(points)-1)]


def clip_box(triangles, low, high, inside):
    close=((triangles.max(axis=1)>=low)&(triangles.min(axis=1)<=high)).all(axis=1)
    chosen=[] if inside else list(triangles[~close])
    for triangle in triangles[close]:
        candidate=triangle
        for axis,bounds in enumerate(zip(low,high)):
            outside,candidate=chop(candidate,axis,bounds[0])
            if not inside:
                chosen.extend(fan(candidate))
            candidate=outside
            if len(candidate)<3:
                break
            outside,candidate=chop(candidate,axis,bounds[1])
            if not inside:
                chosen.extend(fan(outside))
            if len(candidate)<3:
                break
        if inside:
            chosen.extend(fan(candidate))
    return np.asarray(chosen).reshape(-1,3,3)


def upper_band_seam(native, archived, low, high):
    """Return the portions of the inset side/reveal visible at the trim edge."""
    s0,_,z0=low
    s1,_,z1=high
    boundary=np.array([[s0,z0],[s1,z0],[s1,z1],[s0,z1]])
    strips=[]
    for a,b in zip(boundary,np.roll(boundary,-1,axis=0)):
        n=int(np.ceil(np.linalg.norm(b-a)/.135))
        footprint=a+np.linspace(0,1,n+1)[:,None]*(b-a)
        na=mesh_heights(native,footprint)
        ar=mesh_heights(archived,footprint)
        valid=np.isfinite(na)&np.isfinite(ar)&(na>.48)&(ar>.48)
        if not valid.all():
            raise ValueError(f"Native and archived facade polygons do not support the bay seam {a}, {b}")
        p=np.c_[footprint[:,0],na,footprint[:,1]]
        q=np.c_[footprint[:,0],ar,footprint[:,1]]
        for i in range(n):
            strips.extend([[p[i],q[i],q[i+1]],[p[i],q[i+1],p[i+1]]])
    return np.asarray(strips)


def opening_errors(meshes, view):
    pose = np.array(view["from_world_to_wall"])
    probes = np.array(view["window_depth_probes_m"])
    hits = np.fmax.reduce([mesh_heights(mesh.copy().apply_transform(pose),probes[:,:2]) for mesh in meshes])
    error = abs(hits-probes[:,2])
    if not np.isfinite(error).all() or error.max()>PROBE_TOLERANCE_M:
        raise ValueError("Evans calibrated pane or frame is missing from the matched wall")
    return {"windows":view["window_count"],"depth_probes":len(error),"max_depth_error_m":float(error.max())}


def fit_visual_wall(visual, proxy, archive, controls):
    """Trim 12 bounded bands, keeping both perpendicular views in the same shell."""
    fitted = {}
    for name,view in controls["views"].items():
        to_wall = np.array(view["from_world_to_wall"])
        to_world = np.linalg.inv(to_wall)
        old_wall = archive[HOST].copy().apply_transform(to_wall)
        native_wall = proxy.copy().apply_transform(to_wall)
        cut_triangles = visual.copy().apply_transform(to_wall).triangles
        pieces = []
        for lo,hi in np.asarray(view["clip_boxes_m"]):
            removed = clip_box(cut_triangles,lo,hi,inside=True)
            replacement = clip_box(old_wall.triangles,lo,hi,inside=True)
            if not len(removed) or not len(replacement):
                raise ValueError(f"No compatible archived/native Evans {name} wall band")
            cut_triangles = clip_box(cut_triangles,lo,hi,inside=False)
            seam = upper_band_seam(native_wall,old_wall,lo,hi)
            pieces.extend((replacement,seam))
        visual = triangles_mesh(cut_triangles).apply_transform(to_world)
        fitted[name] = {
            "panes":archive[view["archive_windows_node"]],
            "bands":triangles_mesh(np.concatenate(pieces)).apply_transform(to_world),
        }
    meshes = [visual,*(mesh for group in fitted.values() for mesh in group.values())]
    probes = {name:opening_errors(meshes,view) for name,view in controls["views"].items()}
    return visual,fitted,probes


def placement_ids(placements, controls, origin):
    removed = set()
    for view in controls["views"].values():
        pose = np.array(view["from_world_to_wall"])
        boxes = np.asarray(view["clip_boxes_m"])
        for placement in placements:
            if placement.get("feature") != "r6411209":
                continue
            point = trimesh.transform_points([np.asarray(placement["xyz"])+origin],pose)[0]
            lower = boxes[:,0] - [.8,.3,.8]
            upper = boxes[:,1] + [.8,.3,.8]
            if (((point>=lower)&(point<=upper)).all(axis=1)).any():
                removed.add(placement["id"])
    return removed


def evans_photo_stock_ids(placed, origin):
    """Find native repeats to suppress before the normal wall-opening plan."""
    return placement_ids(placed,json.loads(CONTROLS.read_bytes()),np.asarray(origin))


def replay_evans_photo_facades(surface, placed, origin, proxies, finishes, map_source, archive_directory,
                               *, already_suppressed=()):
    """Apply after tint_shell and preserve the original foundation, roof and proxy."""
    if archive_directory is None:
        raise ValueError("Evans replay requires the frozen P214 archive directory")
    pinned = json.loads(FROZEN_MAP.read_bytes())["regional_source_hashes"]["osm_responses_sha256"]
    if map_source["responses_sha256"] != pinned:
        raise ValueError("Evans photo replay requires the frozen P516 Berkeley map snapshot")
    controls = json.loads(CONTROLS.read_bytes())
    world = np.asarray(origin)
    matrix,key = surface.graph[WALL]
    proxy_tf,proxy = proxies[HOST]
    proxy_world = proxy.copy().apply_transform(proxy_tf).apply_translation(world)
    if ROOF not in surface.graph.nodes_geometry or not np.allclose(
            proxy_world.bounds,controls["native_proxy_bounds_m"],atol=.025,rtol=0):
        raise ValueError("Current Evans native shell bounds differ from the registered host")
    visual_world = surface.geometry[key].copy().apply_transform(matrix).apply_translation(world)
    archive = read_archive(Path(archive_directory),controls)
    visual,fitted,probes = fit_visual_wall(visual_world,proxy_world,archive,controls)
    finish = finishes[HOST]
    weathering = finish in {"stone","granite","brick","russet_brick","sand_brick"}
    to_host = np.linalg.inv(matrix)
    visual.apply_translation(-world).apply_transform(to_host)
    replacement = metric_uv(visual,finish,facade_detail=weathering)
    additions = {}
    for view,group in fitted.items():
        for role,body in group.items():
            local = body.copy().apply_translation(-world).apply_transform(to_host)
            name = f"{PATCH_PREFIX}{view}_{role}_building-wall-finish"
            additions[name] = metric_uv(local,finish,facade_detail=weathering) if role=="bands" else local
    pending = placement_ids(placed,controls,world)
    removed = set(already_suppressed) | pending
    if not removed or any(not ident.startswith("facade-r6411209-") for ident in removed):
        raise ValueError("Evans photo replacement did not find the expected native facade modules")
    if already_suppressed and pending:
        raise ValueError("Expected Evans photo modules to be removed before recess planning")
    surface.delete_geometry(key)
    surface.add_geometry(replacement,node_name=WALL,geom_name=WALL,transform=matrix)
    for name,body in additions.items():
        surface.add_geometry(body,node_name=name,geom_name=name,transform=matrix)
    receipt = {"feature":"r6411209","frozen_archive_sha256":controls["archive_sha256"],
               "survey_and_photo_geometry":probes,"suppressed_stock_modules":len(removed),
               "photo_sources":{name:view["calibrated_photograph"] for name,view in controls["views"].items()},
               "native_roof_retained":ROOF,"native_collision_retained":COLLISION}
    return [entry for entry in placed if entry["id"] not in removed],receipt


def verify_native_evans(place, geometry_manifest):
    """Check the actual serialized native scene at the selected pane and frame positions."""
    from benchmark_native import geometry_columns, load_place

    origin = np.asarray(json.loads(geometry_manifest.read_bytes())["assembled_origin_east_up_south_m"])
    controls = json.loads(CONTROLS.read_bytes())
    payload,_,blobs,_,_ = load_place(place)
    visible = []
    found = set()
    for part in payload["meshes"]:
        node = part["node"]
        if node in (ROOF,COLLISION):
            found.add(node)
        if node != WALL and not node.startswith(PATCH_PREFIX):
            continue
        corners = geometry_columns(part,blobs[part["key"]])[0]
        world = (corners+part["center"])*payload["metersPerStud"]+origin
        visible.append(triangles_mesh(world))
    if found != {ROOF,COLLISION} or not visible:
        raise ValueError("Expected the native Evans roof, 3D wall and original collision mesh")
    return {name:opening_errors(visible,view) for name,view in controls["views"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("place",type=Path)
    parser.add_argument("geometry_manifest",type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_native_evans(args.place,args.geometry_manifest),indent=2))
