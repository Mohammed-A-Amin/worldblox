"""Replace the California Hall central upper openings in a decoded native local test."""
import base64
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import shapely
from shapely import Polygon, box
from shapely.affinity import scale
import trimesh

from audit_native_walls import native_walls, read_manifest, streamed_values
from benchmark_native import geometry_columns, once, read
from build_pilot import package
from grade_ground_photo_facade import first_depth
from photo_fit import EDGE, HERE
from worldblox.architectural_facade import WallFrame, panel, returns
from worldblox.architectural_materials import metric_uv
from worldblox.export import write_json

ROOT = Path('build/berkeley-campus-detail')
FEATURE = 'w24024512'
BASE = ROOT / 'ground-photo-final'
REVEAL_DEPTH = -.22


def source_geometry():
    manifest = read_manifest(BASE)
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    original_place = once(BASE)
    meshes, _ = native_walls(original_place, {FEATURE}, origin, manifest["meters_per_stud"])
    stock = meshes[FEATURE].apply_translation(-origin)
    start = np.asarray(EDGE["start"]) - origin[[0,2]]
    stop = start + np.asarray(EDGE["axis"]) * EDGE["length_m"]
    return original_place, origin, stock, WallFrame.from_edge(start, stop)


def rectangles(model, origin):
    photo = np.asarray(model["opening_corners_station_navd88_outward_m"])
    # Keep the observed repetitive stone jambs vertical and the three heads/sills
    # level. Pixel/mapping errors show up in the independent second-photo score.
    tops = float(np.median(photo[:, :2, 1])) - origin[1]
    base = float(np.median(photo[:, 2:, 1])) - origin[1]
    openings = [
        box((one[1,0]+one[2,0])/2, base, (one[0,0]+one[3,0])/2, tops)
        for one in photo
    ]
    return openings


def raw_mesh(triangles):
    pts = np.asarray(triangles).reshape(-1,3)
    return trimesh.Trimesh(pts, np.arange(len(pts)).reshape(-1,3), process=False)


def carve_host(mesh, frame, scope):
    triangles = mesh.triangles
    projected = frame.project(triangles.reshape(-1,3)).reshape(-1,3,3)
    s0,y0,s1,y1 = scope.bounds
    intersecting = np.flatnonzero(
        (projected[:,:,2].min(axis=1) > -.85) & (projected[:,:,2].max(axis=1)< 1.7)
        & (projected[:,:,0].min(axis=1)<s1) & (projected[:,:,0].max(axis=1)>s0)
        & (projected[:,:,1].min(axis=1)<y1) & (projected[:,:,1].max(axis=1)>y0)
    )
    keep = np.ones(len(triangles), dtype=bool)
    clipped = []
    seen_skin = 0.
    for index in intersecting:
        local = projected[index]
        shape = Polygon(local[:,:2])
        if shape.area < 1e-8:
            center = shapely.Point(np.mean(local[:,:2],axis=0))
            keep[index] = not scope.covers(center)
            continue
        cut = shape.intersection(scope)
        if cut.area <= 1e-8:
            continue
        keep[index] = False
        if abs(local[:,2]).max() < .01:
            seen_skin += cut.area
        remnant = shape.difference(scope)
        if remnant.is_empty:
            continue
        local_triangles = np.asarray([
            np.asarray(item.exterior.coords)[:3]
            for item in shapely.get_parts(shapely.constrained_delaunay_triangles(remnant))
        ])
        slope = np.linalg.solve(np.c_[local[:,:2],np.ones(3)],local[:,2])
        winding = np.linalg.det(local[1:,:2]-local[:1,:2])
        reverse = np.linalg.det(local_triangles[:,1:]-local_triangles[:,:1])*winding < 0
        local_triangles[reverse] = local_triangles[reverse,::-1]
        clipped.append(frame.position(
            local_triangles.reshape(-1,2), (local_triangles@slope[:2]+slope[2]).reshape(-1)
        ).reshape(-1,3,3))
    return raw_mesh(np.concatenate([triangles[keep],*clipped])), seen_skin


def photo_windows(frame, scope, openings):
    skins = [panel(frame, scope.difference(shapely.union_all(openings)),0,"granite")]
    glazing, sash = [], []
    for opening in openings:
        back = scale(opening, xfact=.88, yfact=.93, origin="center")
        skins.append(returns(frame,opening.exterior.coords,0,REVEAL_DEPTH,"granite",
                             rear_ring=back.exterior.coords))
        glazing.append(panel(frame,back,REVEAL_DEPTH,"glass"))
        x0,y0,x1,y1 = back.bounds
        for fraction in (.35,.65):
            y = y0+(y1-y0)*fraction
            sash.append(panel(frame,box(x0,y-.022,x1,y+.022),REVEAL_DEPTH+.012,"metal"))
    return {role:metric_uv(trimesh.util.concatenate(parts),role)
            for role,parts in (("granite",skins), ("glass",glazing), ("metal",sash))}


def decoded_mesh(path):
    manifest = json.loads(next(value for _, value in streamed_values(path,{"manifest"})))
    keys = {part["key"]:part for part in manifest["meshes"]}
    blobs = {key:[] for key in keys}
    for (_,key,chunk),body in streamed_values(path,{"Geometry"},keys=keys):
        blobs[key].append((chunk,body))
    return raw_mesh(np.concatenate([
        (geometry_columns(info,base64.b64decode("".join(value for _,value in sorted(blobs[key]))))[0]
          + info["center"]) * manifest["metersPerStud"]
        for key,info in keys.items()
    ]))


def centers(geometry):
    return np.asarray([[region.centroid.x,region.centroid.y] for region in geometry])


def holdout_score(frame, stock, model, origin):
    yard = []
    bounds = model["opening_corners_station_navd88_outward_m"]
    for corners in np.asarray(bounds):
        station, elevation = corners[:,:2].mean(axis=0)
        yard.append([station,elevation+0.15-origin[1]])
    return first_depth(stock,frame,np.asarray(yard))


def main():
    base_place, origin, before, frame = source_geometry()
    fit = read(HERE/"photo-fit.json")
    driver = fit["photos"]["commons-front"]
    holdout = fit["photos"]["commons-holdout"]
    openings = rectangles(driver,origin)
    union = shapely.union_all(openings)
    s0,y0,s1,y1 = union.bounds
    scope = box(s0-.42,y0-.24,s1+.42,y1+.28)
    stock, area = carve_host(before,frame,scope)
    if not 0.35*scope.area < area < 1.05*scope.area:
        raise ValueError("No continuous host to support the central window patch")
    meshes = photo_windows(frame,scope,openings)
    scene = trimesh.Scene()
    scene.add_geometry(metric_uv(stock, "granite"),node_name="california_hall_preserved_host")
    for role,mesh in meshes.items():
        scene.add_geometry(mesh,node_name=f"california_hall_photo_{role}")
    target = frame.position([[(s0+s1)/2,(y0+y1)/2]],0)[0]
    eye = frame.position([[(s0+s1)/2+3.,(y0+y1)/2-6]],16)[0]
    view = {"id":"California Hall West","eye":(eye/.28).tolist(),"target":(target/.28).tolist()}
    with base_place.open("rb") as stream:
        parent_hash = file_digest(stream,"sha256").hexdigest()
    preview = package(scene,"California Hall - Ground-photo window candidate",HERE,{},[],[view],parent_hash)
    packed = decoded_mesh(preview)
    packed_hits = holdout_score(frame, packed, holdout, origin)
    original_hits = holdout_score(frame, before, holdout, origin)
    if not np.all(np.abs(packed_hits-REVEAL_DEPTH)<.001):
        raise ValueError("Packed openings failed the independent photo centroids")
    interior_geometry = [
        {"station_height_size_m": [round(mouth.bounds[0],4), round(mouth.bounds[1]+origin[1],4),
            round(mouth.bounds[2]-mouth.bounds[0],4), round(mouth.bounds[3]-mouth.bounds[1],4)]}
        for mouth in openings
    ]
    corners_2009 = np.asarray(driver["opening_corners_station_navd88_outward_m"])
    corners_2006 = np.asarray(holdout["opening_corners_station_navd88_outward_m"])
    cross_photo = np.linalg.norm((corners_2009-corners_2006)[:,:,:2],axis=-1)
    before_scene = trimesh.Scene(metric_uv(before,"granite"))
    for label,item in (("before",before_scene),("photo-fitted",scene)):
        (HERE/f"{label}.glb").write_bytes(item.export(file_type="glb"))
        write_json(HERE/f"{label}.json",view)
    write_json(HERE/"review.json",{
        "feature":FEATURE,"scope":"central upper triplet on west facade",
        "status":"standalone native candidate verified",
        "native_source": str(base_place),"native_source_sha256":parent_hash,
        "native_candidate": str(preview),
        "primary_photo":{"url":"https://commons.wikimedia.org/wiki/File:California_Hall_(Berkeley,_CA).JPG",
                         "date":"2009-04-26","credit":"Sanfranman59","license":"CC BY-SA 3.0"},
        "holdout_photo":{"url":"https://commons.wikimedia.org/wiki/File:California_Hall.JPG",
                         "date":"2006-04-21 (EXIF)","license":"public domain per file record"},
        "official_photo":{"url":"https://odac.berkeley.edu/wayfinding/campus-buildings/california-hall",
                         "date":None,"use":"reference only; capture date not provided"},
        "architectural_record":{"url":"https://npgallery.nps.gov/NRHP/GetAsset/f57a5eaf-5772-449f-8f05-0252c204b52c#page=19",
                                "date":"1982 registration","use":"central upper triplet and hood description"},
        "photo_corner_agreement_m":{"n":cross_photo.size,"median":float(np.median(cross_photo)),
                                     "p90":float(np.quantile(cross_photo,.9)),"max":float(cross_photo.max())},
        "raw_photo_pose_fit":fit,
        "masonry_host_area_removed_m2":area,"panel_scope_m2":scope.area,
        "window_bounds_south_to_north_reference":interior_geometry,
        "heldout_center_rays":{"baseline_first_hit_offset_m":original_hits.tolist(),
                               "replacement_first_hit_offset_m":packed_hits.tolist()},
        "removed_central_wall_projection":False,
        "limitations":[
            "A modeled 22cm reveal at the inherited footprint plane. The measured central wall is approximately 65cm inward.",
            "The pre/post probe confirms native window placement and modeled depth. Photographs do not independently measure glass depth.",
            "The standalone visual benchmark uses granite throughout the existing shell. The source campus and its collision are separate.",
            "The standalone package is a local visual comparison and contains no restricted photo pixels.",
            "The main entrance, south accessible doorway, obscured base and the opposite facade remain outside this patch.",
        ],
    })
    print("photo corners",np.round(cross_photo,3),"rays before",original_hits,"rays after",packed_hits)
    print("masonry removed",area,"scope",scope.area,"candidate",preview)


if __name__ == "__main__":
    main()
