"""Replay Campbell Hall's surveyed north gallery above its existing campus forecourt."""

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import trimesh
from trimesh.visual.texture import TextureVisuals

from native_evans_photo_replay import clip_box
from worldblox.experiment import mesh_heights


HERE = Path(__file__).resolve().parent
MAP_PIN = HERE.parent / "p516-review.json"
ORIGIN = np.array([783.0683062573597,57.0,405.1282866519269])
EDGE_POINT = np.array([853.4828641779997,255.3529140467279])
ALONG = np.array([0.9570357500499572,-0.2899699521093791])
OUTWARD = np.array([-0.2899699521093791,-0.9570357500499572])
HOST = "r01_c06_w24024499.0_0_0_0_building"
WALL = HOST+"-wall-finish"
WALL_ID = "w24024499.0-0-2"
SUPPORT = ("r01_c06_ground","r01_c06_concrete_2")
NEARBY = ("r01_c05_","r01_c06_","r02_c05_","r02_c06_")
ARCHIVE_HASH = "5cb6021973ba6b0b723bb25f63e9f6e34627d46ee2d1bc400a1d547981c3b45e"
PIERS = np.array([8.000136613845825,11.068721771240234,14.016868472099304,17.1604905128479,
                  20.181010723114014,23.249796390533447,26.21171154975891])
STATION_START,STATION_END = 7.470136613845825,26.74171154975891
FLOOR,BEAM_TOP = 103.19999694824219,108.75999694824219
SHELL_BOUNDS = [[-3.890187,101.924561,-36.445339],[28.887679,127.559997,.000002]]
STOCK = {
    *[f"facade-{WALL_ID}-{i}-0" for i in range(1,7)],
    *[f"trim-{WALL_ID}-base-0-{i}" for i in (2,3,4)],
    *[f"trim-{WALL_ID}-base-2-{i}" for i in (0,1)],
}
STRUCTURE = {"beam","gallery_floor","recess_backing","west_return","east_return",
             *[f"pier_{i}" for i in range(1,8)]}
SOURCES = {
    "north_approach_and_entry": "https://odac.berkeley.edu/wayfinding/campus-buildings/campbell-hall",
    "ucop_design_elevation_and_floor_plan": "https://www.ucop.edu/design-construction-services/design-matters/ucb_campbellhall.pdf",
    "independent_ground_image": "https://commons.wikimedia.org/wiki/File:Campbell_Hall_-_2015-07-25.JPG",
    "independent_ground_image_credit": "James Lin, 2015-07-25, CC BY-SA 4.0",
    "primary_survey": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
    "older_survey": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json",
}


def wall_pose(origin):
    if not np.allclose(origin,ORIGIN,atol=.0001,rtol=0):
        raise ValueError("Campbell colonnade requires the frozen Berkeley assembly frame")
    shift=np.asarray(origin)[[0,2]]-EDGE_POINT
    return np.array([[ALONG[0],0,ALONG[1],ALONG@shift],[0,1,0,origin[1]],
                     [OUTWARD[0],0,OUTWARD[1],OUTWARD@shift],[0,0,0,1]])


def campbell_colonnade_stock_ids(placed, origin, templates):
    """Identify only the planned generic north modules covered by the local gallery."""
    pose=wall_pose(origin)
    found=set()
    for item in placed:
        if item.get("wall")!=WALL_ID:
            continue
        dx,dz=item["along"]
        rotate=np.array([[dx,0,-dz,0],[0,1,0,0],[dz,0,dx,0],[0,0,0,1]])
        scale=np.diag([item.get(key,1.) for key in ("widthScale","heightScale","depthScale")]+[1.])
        translate=trimesh.transformations.translation_matrix(item["xyz"])
        local=templates[item["kit"]].copy().apply_transform(pose@translate@rotate@scale)
        a,b=local.bounds
        if a[2]<.35 and b[2]>-.5 and a[0]<STATION_END and b[0]>STATION_START and a[1]<FLOOR+3.95 and b[1]>FLOOR:
            found.add(item["id"])
    if found!=STOCK:
        raise ValueError(f"Campbell's north stock modules changed: {sorted(found^STOCK)}")
    return found


def archive_parts(asset):
    path=Path(asset)
    with path.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest()!=ARCHIVE_HASH:
            raise ValueError(f"Campbell colonnade requires the frozen area 50 asset: {path}")
    scene=trimesh.load_scene(path,process=False)
    if len(scene.graph.nodes_geometry)!=45 or not STRUCTURE<=set(scene.graph.nodes_geometry):
        raise ValueError("The verified Campbell photo fit needs its 45 measured or authored solids")
    result={}
    for node in sorted(scene.graph.nodes_geometry):
        transform,key=scene.graph[node]
        mesh=scene.geometry[key].copy().apply_transform(transform)
        if not mesh.is_volume or mesh.visual.kind!="vertex":
            raise ValueError(f"Campbell archive has an open or uncolored part at {node}")
        result[node]=mesh
    return result


def slot_parts(mesh,low,high):
    """Split a solid around a slot so even convex hulls cannot fill the opening."""
    working=mesh.bounds.copy()+np.array([-.02,.02])[:,None]
    parts=[]
    for axis in (2,0,1):
        for side in (0,1):
            limits=working.copy()
            if side==0:
                limits[1,axis]=min(limits[1,axis],low[axis])
            else:
                limits[0,axis]=max(limits[0,axis],high[axis])
            if (np.diff(limits,axis=0)<=.0001).any():
                continue
            cutter=trimesh.creation.box(bounds=limits)
            cut=trimesh.boolean.intersection([mesh,cutter],engine="manifold")
            if not len(cut.faces):
                continue
            boundary=(low if side==0 else high)[axis]
            exit_offset=(cut.vertices[:,axis]-boundary)*(1 if side==0 else -1)
            if not cut.is_volume or exit_offset.max()>.001:
                raise ValueError("Campbell closed fragment crossed the protected route slot")
            parts.append(cut)
        working[0,axis]=max(working[0,axis],low[axis])
        working[1,axis]=min(working[1,axis],high[axis])
        if (np.diff(working,axis=0)<=.0001).any():
            break
    if not parts or sum(part.volume for part in parts)>mesh.volume+.01:
        raise ValueError("Campbell collision fragments have inconsistent volume")
    return parts


def triangle_trim(mesh, to_wall, low, high):
    """Clip the visible pieces and retain original UVs and vertex colors outside the pocket."""
    local=trimesh.transform_points(mesh.vertices,to_wall)[mesh.faces]
    overlaps=((local.max(axis=1)>=low)&(local.min(axis=1)<=high)).all(axis=1)
    kept=~overlaps
    additions=[]
    sources=[]
    weights=[]
    for index in np.flatnonzero(overlaps):
        triangle=local[index:index+1]
        clipped=clip_box(triangle,low,high,inside=False)
        if len(clipped)==1 and np.array_equal(triangle,clipped):
            kept[index]=True
            continue
        length=np.linalg.norm(np.cross(clipped[:,1]-clipped[:,0],clipped[:,2]-clipped[:,0]),axis=1)
        clipped=clipped[length>1e-8].reshape(-1,3)
        if not len(clipped):
            continue
        barycentric=trimesh.triangles.points_to_barycentric(np.repeat(triangle,len(clipped),axis=0),clipped)
        additions.append(trimesh.transform_points(clipped,np.linalg.inv(to_wall)))
        sources.extend([index]*len(clipped))
        weights.extend(barycentric)
    if kept.all():
        raise ValueError("No native visual faces matched the Campbell pocket")
    new=np.concatenate(additions) if additions else np.empty((0,3))
    faces=np.vstack((mesh.faces[kept],np.arange(len(mesh.vertices),len(mesh.vertices)+len(new)).reshape(-1,3)))
    result=trimesh.Trimesh(np.vstack((mesh.vertices,new)),faces,process=False)
    if len(new):
        weights=np.asarray(weights)
        source=mesh.faces[sources]
        def sample(values):
            values=np.asarray(values)
            extras=np.einsum("ij,ijk->ik",weights,values[source])
            return np.vstack((values,extras))
    else:
        def sample(values):
            return values
    if mesh.visual.kind=="texture":
        uv=mesh.visual.uv
        result.visual=TextureVisuals(uv=sample(uv) if uv is not None else None, material=mesh.visual.material)
    elif mesh.visual.kind in {"vertex","face"}:
        result.visual.vertex_colors=np.rint(sample(mesh.visual.vertex_colors)).astype("u1")
    result.remove_unreferenced_vertices()
    return result


def scene_body(scene,node):
    pose,key=scene.graph[node]
    return pose,key,scene.geometry[key]


def neighborhood(surface,pose):
    """Read the unmodified walking geometry that touches the two affected native nodes."""
    bodies=[]
    for node in surface.graph.nodes_geometry:
        if node in SUPPORT or not node.startswith(NEARBY):
            continue
        if not (node.endswith("_ground") or any(f"_{role}_" in node for role in
                ("pavers","concrete","brick","asphalt","gravel","wood-deck"))):
            continue
        transform,_,mesh=scene_body(surface,node)
        body=mesh.copy().apply_transform(pose@transform)
        samples=body.triangles[:,:,[0,2]]
        keep=((samples.max(axis=1)>[6,-3])&(samples.min(axis=1)<[28,4])).all(axis=1)
        if keep.any():
            triangles=body.triangles[keep].reshape(-1,3)
            bodies.append(trimesh.Trimesh(triangles,np.arange(len(triangles)).reshape(-1,3),process=False))
    return bodies


def frontal_depth(mesh, samples):
    swap=np.eye(4)[[0,2,1,3],:]
    return mesh_heights(mesh.copy().apply_transform(swap),samples)


def grade_geometry(host, patch, old_floor, new_floor):
    bays=(PIERS[:-1]+PIERS[1:])*.5
    samples=np.array([[s,FLOOR+h] for s in bays for h in (.25,.64,1.15,1.65,2.05,2.45,3.15)])
    hulls=[part.convex_hull for part in (*host,*(patch[name] for name in STRUCTURE))]
    visible=frontal_depth(trimesh.util.concatenate(hulls),samples)
    if not np.isfinite(visible).all() or visible.max()>-1.80:
        raise ValueError("Campbell colonnade collision would block a photographed bay")
    s=np.arange(STATION_START+.012,STATION_END,.07)
    d=np.arange(-2.12,.832,.027)
    in_bays=s[np.min(abs(s[:,None]-PIERS),axis=1)>.64]
    interior=np.c_[np.repeat(in_bays,len(d)),np.tile(d,len(in_bays))]
    interior_y=mesh_heights(new_floor,interior)
    if not np.isfinite(interior_y).all() or np.max(abs(interior_y-FLOOR))>.02:
        raise ValueError("Campbell collidable walking floor is absent or buried")
    seam=np.c_[np.repeat(bays,23),np.tile(np.linspace(.80,1.75,23),len(bays))]
    seam_y=mesh_heights(new_floor,seam).reshape(6,-1)
    seam_delta=np.max(abs(np.diff(seam_y,axis=1)))
    entry=np.c_[np.full(59,18.07),np.linspace(-.25,2.70,59)]
    entry_y=mesh_heights(new_floor,entry)
    entry_delta=np.max(abs(np.diff(entry_y)))
    if not np.isfinite(seam_y).all() or not np.isfinite(entry_y).all() or seam_delta>.075 or entry_delta>.055:
        raise ValueError("Campbell stepped too far from its retained native approach")
    # The north OSM footway has a supported plaza-side lane, with a separate entrance spur.
    # Bounding boxes make this conservative even if Studio convexifies a closed part.
    avatar_radius=.28
    lateral_low=[STATION_START-.35,FLOOR+.05,1.55-avatar_radius]
    lateral_high=[STATION_END+.35,FLOOR+2.20,1.55+avatar_radius]
    entry_low=[18.07-avatar_radius,FLOOR+.05,-.25]
    entry_high=[18.07+avatar_radius,FLOOR+2.20,2.70]
    for body in hulls:
        lo,hi=body.bounds
        if any(((hi>lower)&(lo<upper)).all() for lower,upper in (
                (lateral_low,lateral_high),(entry_low,entry_high))):
            raise ValueError("A Campbell structural fragment blocks a protected pedestrian lane")
    exterior=np.c_[np.linspace(STATION_START-.35,STATION_END+.35,290),np.full(290,1.55)]
    before=mesh_heights(old_floor,exterior)
    after=mesh_heights(new_floor,exterior)
    paired=np.isfinite(before)
    if not paired.any() or not np.allclose(before[paired],after[paired],atol=.002,rtol=0):
        raise ValueError("Campbell replay changed the protected exterior path")
    return {"protected_exterior_probes":int(paired.sum()),"interior_support_probes":len(interior),
            "bay_convex_clearance_probes":len(samples),"bay_approach_worst_seam_m":float(seam_delta),
            "entry_centerline_probes":len(entry),"entry_max_sample_height_change_m":float(entry_delta),
            "narrowest_open_bay_m":float(np.diff(PIERS).min()-1.06),
            "protected_lane_avatar_radius_m":avatar_radius,"protected_lane_ceiling_m":2.20}


def replay_campbell_colonnade(surface, placed, origin, proxies, map_source, asset, *, suppressed_stock):
    """Add the colonnade and closed support after tinting; update only the named native nodes."""
    reference=json.loads(MAP_PIN.read_bytes())["regional_source_hashes"]["osm_responses_sha256"]
    if map_source["responses_sha256"]!=reference:
        raise ValueError("Campbell colonnade requires the frozen P516 Berkeley map")
    pose=wall_pose(origin)
    if set(suppressed_stock)!=STOCK or any(item["id"] in STOCK for item in placed):
        raise ValueError("Campbell gallery requires all eleven scoped legacy modules to be suppressed")
    patch=archive_parts(asset)
    wall_patch={name:mesh.copy().apply_transform(pose) for name,mesh in patch.items()}
    proxy_tf,proxy=proxies[HOST]
    shell=proxy.copy().apply_transform(pose@proxy_tf)
    if not shell.is_volume or not np.allclose(shell.bounds,SHELL_BOUNDS,atol=.02,rtol=0):
        raise ValueError("Campbell host collider differs from the verified v2 campus")
    host_pieces=slot_parts(shell,[STATION_START,FLOOR-.14,-2.30],[STATION_END,BEAM_TOP+.005,1.10])
    removed_volume=shell.volume-sum(piece.volume for piece in host_pieces)
    if not 230<removed_volume<270:
        raise ValueError(f"Unexpected Campbell host aperture volume {removed_volume:.2f} m³")
    lo=[STATION_START+.01,FLOOR-.14,-2.216]
    hi=[STATION_END-.01,FLOOR+.62,.84]
    support_parts={}
    visual_edits={}
    original=[]
    for name in SUPPORT:
        tf,key,body=scene_body(surface,name)
        working=body.copy().apply_transform(tf)
        working.merge_vertices(digits_vertex=4,merge_tex=True,merge_norm=True)
        working.update_faces(working.nondegenerate_faces())
        working.apply_transform(pose)
        if not working.is_volume:
            raise ValueError(f"Campbell original ground does not have a closed surface at {name}")
        original.append(working)
        support_parts[name]=slot_parts(working,lo,hi)
        visual_edits[name]=(tf,key,triangle_trim(body,pose@tf,lo,hi))
    wall_tf,wall_key,wall=scene_body(surface,WALL)
    wall_lo=[STATION_START,FLOOR,-.45]
    wall_hi=[STATION_END,BEAM_TOP,.15]
    trimmed_wall=triangle_trim(wall,pose@wall_tf,wall_lo,wall_hi)
    visual_edits[WALL]=(wall_tf,wall_key,trimmed_wall)
    bays=(PIERS[1:]+PIERS[:-1])*.5
    old_visual=trimmed_wall.copy().apply_transform(pose@wall_tf)
    bay_openings=np.c_[bays,np.full(len(bays),FLOOR+1.61)]
    if np.nanmax(frontal_depth(trimesh.util.concatenate([old_visual,*wall_patch.values()]),bay_openings))>-1.80:
        raise ValueError("Campbell photo-fit bays remain visually occluded by the native wall")
    shared=neighborhood(surface,pose)
    old_floor=trimesh.util.concatenate([*original,*shared])
    edited=[part for pieces in support_parts.values() for part in pieces]
    new_floor=trimesh.util.concatenate([*edited,*shared,wall_patch["gallery_floor"]])
    scores=grade_geometry(host_pieces,wall_patch,old_floor,new_floor)
    assembly=np.linalg.inv(pose)
    relative={HOST:host_pieces,**support_parts}
    replacements={}
    for name,pieces in relative.items():
        if name.endswith("_ground"):
            # The original ground key disables its uncut collision and has a 128-stud packing limit.
            # Its smallest closed piece fits that limit. Other fragments use the normal limits.
            span=lambda body: np.ptp(trimesh.transform_points(body.vertices,assembly),axis=0).max()
            pieces=sorted(pieces,key=span)
            if span(pieces[0])>=35.8:
                raise ValueError("Campbell needs a closed ground fragment within the terrain packing limit")
        replacements[name]=(assembly,pieces[0])
        for index,part in enumerate(pieces[1:],1):
            replacements[f"{name}_campbell_fragment_{index}"]=(assembly,part)
    proxies.update(replacements)
    for name,(tf,key,body) in visual_edits.items():
        surface.delete_geometry(key)
        surface.add_geometry(body,node_name=name,geom_name=name,transform=tf)
    collision_nodes=[]
    for group,body in patch.items():
        name=f"r01_c06_campbell_north_{group}"
        surface.add_geometry(body,node_name=name,geom_name=name)
        if group in STRUCTURE:
            collision_nodes.append(name)
    return {"feature":"w24024499.0","sources":SOURCES,"archive_sha256":ARCHIVE_HASH,"seven_piers":7,"open_bays":6,
            "suppressed_stock":sorted(STOCK),"collision_fragments":{name:len(pieces) for name,pieces in relative.items()},
            "removed_host_collision_m3":float(removed_volume),"measurements":scores,"walkable_nodes":sorted(collision_nodes)}
