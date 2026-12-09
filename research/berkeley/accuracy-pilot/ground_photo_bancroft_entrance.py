"""Replay the ground-photo and LiDAR fit of Bancroft Library's east entrance."""

from pathlib import Path
import json

import numpy as np
import shapely
from shapely.geometry import Polygon, box
import trimesh
from trimesh.visual.texture import TextureVisuals

from worldblox.experiment import mesh_heights
from worldblox.export import linear_colors


TILE = "r02_c05"
FRAME_ID = "w24024508-e0001"
FRAME = (
    (727.2592920246028, 316.488437413174),
    (0.2858358048148554, 0.958278609114199),
    (0.958278609114199, -0.2858358048148554),
)
FROZEN_MAP = Path(__file__).resolve().parents[1] / "p516-review.json"
SOURCES = {
    "ground_photograph": "https://odac.berkeley.edu/wayfinding/campus-buildings/bancroft-library",
    "ground_photograph_description": "UC Berkeley east frontage, east access path and south entry",
    "full_facade_photograph": (
        "https://commons.wikimedia.org/wiki/File:Bancroft_Library_-_University_of_California,_Berkeley_-_DSC04902.JPG"
    ),
    "full_facade_photograph_credit": "Daderot, 2013-11-15, CC0",
    "oblique_project_reference": "https://www.taylorengineers.com/work-detail/bancroft-library",
    "measurements": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
    "independent_check": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json",
}
WALKS = {"ground", "concrete", "pavers", "brick", "gravel"}
UPPER = (25.38, 29.39)
CHEEKS = ((24.12, UPPER[0]), (UPPER[1], 30.59))
LANDING = (24.00, 30.56)
LOWER = ((23.50, 30.96), (23.26, 31.34), (23.15, 31.48))
BOTTOM = 93.65
UPPER_TREADS = [(0., 95.28), (2.76, 95.135), (3.18, 94.995), (3.58, 94.875),
                (3.97, 94.755), (4.34, 94.635)]
LANDING_TREAD = (4.75, 94.49)
LOWER_TREADS = [(5.93, 94.355), (6.31, 94.23), (6.73, 94.105)]
APRON_EDGE = 8.35
CONNECTOR_DEPTH = (.32,1.43)
CONNECTOR_DEPTH_KNOTS = [.32,.60,.87,1.09,1.25,1.43]
CONNECTOR_END = 39.4
CONNECTOR_PROFILE = [(29.39,95.28),(31.0,95.18),(33.0,95.088),
                     (35.4,94.96),(37.4,94.865),(38.6,94.785)]


def profile_pieces():
    intervals = UPPER_TREADS[1:] + [LANDING_TREAD] + LOWER_TREADS + [(APRON_EDGE, None)]
    treads = UPPER_TREADS + [LANDING_TREAD] + LOWER_TREADS
    widths = [UPPER] * len(UPPER_TREADS) + [LANDING, *LOWER]
    return [(width[0], width[1], lo[0], hi[0], lo[1])
            for width, lo, hi in zip(widths, treads, intervals)]


def support_footprint():
    areas = [box(s0, d0, s1, d1) for s0, s1, d0, d1, y in profile_pieces()]
    areas.extend(box(lo, 1.44, hi, 4.78) for lo, hi in CHEEKS)
    areas.append(box(UPPER[1], CONNECTOR_DEPTH[0], CONNECTOR_END, CONNECTOR_DEPTH[1]))
    return shapely.union_all(areas)


def pose_for(frame, origin):
    start, along, out = frame
    pose = np.eye(4)
    pose[[0, 2], 0] = along
    pose[[0, 2], 2] = out
    pose[[0, 2], 3] = start
    pose[:3,3] -= origin
    return pose


def slab(s0, s1, d0, d1, y, far=None):
    mesh = trimesh.creation.box(bounds=((s0, BOTTOM, d0), (s1, y, d1)))
    if far is not None:
        right_edge = (mesh.vertices[:, 2] > d0) & (mesh.vertices[:, 1] > BOTTOM)
        mesh.vertices[right_edge, 1] = np.where(mesh.vertices[right_edge, 0] < (s0+s1)/2, far[0], far[1])
    return mesh


def rod(a, b, radius):
    return trimesh.creation.cylinder(radius, segment=(a, b), sections=10)


def assemble_fittings(apron_heights, connector_end_y):
    treads = [slab(s0,s1,d0,d1,y) for s0,s1,d0,d1,y in profile_pieces()[:-1]]
    _,_,d0,d1,y = profile_pieces()[-1]
    treads.extend(slab(left[0],right[0],d0,d1,y,far=(left[1],right[1]))
                  for left,right in zip(apron_heights,apron_heights[1:]))
    center_y = connector_end_y[3]
    cross_fall = connector_end_y-center_y
    connector_heights = CONNECTOR_PROFILE + [(CONNECTOR_END,center_y)]
    for (s0,y0),(s1,y1) in zip(connector_heights,connector_heights[1:]):
        lateral_scale = np.clip((np.array([s0,s1])-34.)/(CONNECTOR_END-34.),0,1)
        section = np.array([y0,y1])[:,None]+lateral_scale[:,None]*cross_fall
        for k,(d0,d1) in enumerate(zip(CONNECTOR_DEPTH_KNOTS,CONNECTOR_DEPTH_KNOTS[1:])):
            deck = slab(s0,s1,d0,d1,y0)
            top = deck.vertices[:,1]>BOTTOM
            ix = (deck.vertices[top,0]>s0).astype(int)
            iz = (deck.vertices[top,2]>d0).astype(int)+k
            deck.vertices[top,1] = section[ix,iz]
            treads.append(deck)
    cheek_profile = [(1.44,95.575), (2.73,95.535), (3.16,95.435), (3.56,95.316),
                     (3.93,95.245), (4.34,95.130), (4.57,94.995), (4.78,None)]
    cheeks = [slab(s0,s1,a[0],b[0],a[1]) for s0,s1 in CHEEKS for a,b in zip(cheek_profile,cheek_profile[1:])]
    railings = []
    for s,d0,d1 in ((25.47,2.39,5.03),(27.385,2.35,6.96),(29.30,2.39,5.03)):
        depths = [d0, 2.76, 4.75, 5.93, 6.73, d1] if d1 > 6 else [d0,2.76,4.75,d1]
        ground = np.interp(depths, [2.35,2.76,4.75,5.93,6.73,6.96],
                           [95.28,95.28,94.49,94.49,94.105,94.105])
        railings.extend(rod((s,y+.89,a),(s,z+.89,b),.027)
                        for a,b,y,z in zip(depths,depths[1:],ground,ground[1:]))
        for d in np.linspace(d0+.075,d1-.075,5 if d1 > 6 else 4):
            top = np.interp(d,depths,ground)+.89
            base = next(y for s0,s1,a,b,y in profile_pieces() if a <= d < b)
            railings.append(rod((s,base-.015,d),(s,top,d),.023))
            railings.append(rod((s,base-.011,d),(s,base+.021,d),.052))
    return {
        "concrete": (treads, (181,173,157,255)),
        "limestone": (cheeks, (176,162,139,255)),
        "handrails": (railings, (64,66,62,255)),
    }


def split_under_support(triangle, cut):
    planar = triangle[:,[0,2]]
    polygon = Polygon(planar)
    if polygon.area < 1e-10:
        return np.empty((0,3,3)) if cut.covers(shapely.Point(planar.mean(axis=0))) else None
    if not polygon.intersects(cut):
        return None
    leftover = polygon.difference(cut)
    if leftover.area >= polygon.area-1e-10:
        return None
    if leftover.is_empty:
        return np.empty((0,3,3))
    parts = shapely.get_parts(leftover)
    shapes = shapely.get_parts(shapely.constrained_delaunay_triangles(parts))
    new = shapely.get_coordinates(shapes).reshape(-1,4,2)[:,:3]
    basis = planar[1:]-planar[0]
    reversed_faces = np.linalg.det(new[:,1:]-new[:,:1])*np.linalg.det(basis) < 0
    new[reversed_faces] = new[reversed_faces,::-1]
    uv = (new-planar[0]) @ np.linalg.inv(basis)
    return np.concatenate((1-uv.sum(axis=-1,keepdims=True),uv),axis=-1)


def trim_mesh(mesh, pose, cut):
    local = trimesh.transform_points(mesh.vertices,np.linalg.inv(pose))[mesh.faces]
    projected = local[:,:,[0,2]]
    lo,hi = np.array(cut.bounds).reshape(2,2)
    close = ((projected.max(axis=1) >= lo) & (projected.min(axis=1) <= hi)).all(axis=1)
    close &= local[:,:,1].max(axis=1) > BOTTOM
    touched = []
    extras = []
    weights = []
    for ind in np.flatnonzero(close):
        split = split_under_support(local[ind],cut)
        if split is None:
            continue
        touched.append(ind)
        if len(split):
            extras.extend([ind]*len(split))
            weights.extend(split)
    if not touched:
        return mesh,0
    kept = np.setdiff1d(np.arange(len(mesh.faces)),touched,assume_unique=True)
    fields = {}
    if mesh.visual.kind == "texture":
        if mesh.visual.uv is not None:
            fields["uv"] = mesh.visual.uv
    elif mesh.visual.kind in {"vertex","face"}:
        fields["color"] = mesh.visual.vertex_colors
    values = {}
    for key,field in dict(vertices=mesh.vertices,**fields).items():
        field = np.asarray(field)
        new = np.asarray(weights) @ field[mesh.faces[extras]] if extras else field[:0]
        values[key] = np.concatenate((field,new.reshape(-1,field.shape[-1])))
    faces = np.vstack((mesh.faces[kept],
                       np.arange(len(mesh.vertices),len(values["vertices"])).reshape(-1,3)))
    replacement = trimesh.Trimesh(values["vertices"],faces,process=False)
    if mesh.visual.kind == "texture":
        replacement.visual = TextureVisuals(uv=values.get("uv"),material=mesh.visual.material)
    if "color" in values:
        replacement.visual.vertex_colors = np.rint(values["color"]).astype("u1")
    replacement.remove_unreferenced_vertices()
    return replacement,len(touched)


def owned_surfaces(scene):
    return [(node,tf,key,role) for node in scene.graph.nodes_geometry if node.startswith(TILE+"_")
            for tf,key in (scene.graph[node],)
            if (role := node.removeprefix(TILE+"_").split("_")[0]) in WALKS | {"metal"}
            and "bancroft" not in node]


def replay_bancroft_entrance(scene, origin, map_source):
    """Replace the mapped east stair and fit its side path before native mesh packing."""
    frozen = json.loads(FROZEN_MAP.read_bytes())["regional_source_hashes"]["osm_responses_sha256"]
    if map_source["responses_sha256"] != frozen:
        raise ValueError("Bancroft entrance requires the frozen P516 Berkeley map snapshot")
    pose = pose_for(FRAME,np.asarray(origin))
    cut = support_footprint()
    stock_rails = box(26.10,1.05,28.17,6.68)
    stock = owned_surfaces(scene)
    apron_stations = np.linspace(*LOWER[-1],33)
    apron = np.c_[apron_stations,np.zeros(len(apron_stations)),np.full(len(apron_stations),APRON_EDGE)]
    apron_xy = trimesh.transform_points(apron,pose)[:,[0,2]]
    surfaces = [scene.geometry[key].copy().apply_transform(tf) for _,tf,key,role in stock if role in WALKS]
    if not surfaces:
        raise ValueError("Bancroft entrance needs its frozen native ground and paving")
    walking = trimesh.util.concatenate(surfaces)
    far_heights = mesh_heights(walking,apron_xy) + origin[1]
    sections = len(CONNECTOR_DEPTH_KNOTS)
    connector = np.c_[np.full(sections,CONNECTOR_END),np.zeros(sections),CONNECTOR_DEPTH_KNOTS]
    connector_xy = trimesh.transform_points(connector,pose)[:,[0,2]]
    connector_heights = mesh_heights(walking,connector_xy) + origin[1]
    if not np.isfinite(connector_heights).all() or abs(connector_heights-94.75).max()>.10:
        raise ValueError(f"Open or incompatible Bancroft side path seam: {connector_heights}")
    if not np.isfinite(far_heights).all() or abs(far_heights-LOWER_TREADS[-1][1]).max()>.17:
        raise ValueError(f"Open or incompatible lower apron to plaza seam: {far_heights}")
    changes = {}
    replacements = {}
    for node,tf,key,role in stock:
        modified,n = trim_mesh(scene.geometry[key],np.linalg.inv(tf)@pose,
                              stock_rails if role == "metal" else cut)
        if not n:
            continue
        changes[node] = n
        replacements[key] = modified
    if not any("_ground" in key for key in changes) or not any("_concrete_" in key for key in changes):
        raise ValueError(f"Expected to replace the stocked entrance ground and steps: {changes}")
    inserted = {}
    inserts = {}
    for number,(role,(pieces,rgba)) in enumerate(assemble_fittings(np.c_[apron_stations,far_heights],connector_heights).items()):
        mesh = trimesh.util.concatenate(pieces)
        if not mesh.is_volume:
            raise ValueError(f"Invalid {role} solids at Bancroft entrance")
        mesh.visual.vertex_colors = linear_colors(np.tile(rgba,(len(mesh.vertices),1)).astype("u1"))
        suffix = "_building-wall-finish" if role in {"concrete", "limestone"} else ""
        key = f"{TILE}_{role}_bancroft_{number:02}{suffix}"
        inserts[key] = mesh
        inserted[role] = key
    for key,mesh in replacements.items():
        if len(mesh.faces):
            scene.geometry[key] = mesh
        else:
            scene.delete_geometry(key)
    for key,mesh in inserts.items():
        scene.add_geometry(mesh,node_name=key,geom_name=key,transform=pose)
    return {"status":"fitted","walkable_nodes":[inserted["concrete"]],"nodes":inserted,
            "wall_edge":FRAME_ID,"mapped_steps":"w1033736261","mapped_side_route":"w1033736260",
            "sources":SOURCES,
            "changed_native_faces":changes,"apron_seam_elevation_range_m":[float(far_heights.min()),float(far_heights.max())],
            "upper_stair_clear_width_m":UPPER[1]-UPPER[0],
            "total_risers":len(UPPER_TREADS)+len(LOWER_TREADS),
            "approach_polygon_m2":cut.area,
            "connector_end_elevation_m":connector_heights.tolist(),
            "connector_length_m":CONNECTOR_END-UPPER[1],
            "profiles":profile_pieces()}
