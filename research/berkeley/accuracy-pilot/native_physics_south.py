"""Apply the verified east-bay Physics South photo transfer to an uncut campus shell."""

from hashlib import file_digest

import numpy as np
from shapely import STRtree, box, union_all
import trimesh

from facade_detail import DETAIL_PREFIX, cut_openings
from grade_physics_east_bay import EDGE, FEATURE, PEER_SECTION, PHOTO, bay_geometry, photo_fits
from measure_physics_facades import EAST
from realism_study import read
from worldblox.architectural_facade import WallFrame
from worldblox.architectural_materials import metric_uv


SURVEY_EDGE_SHA = "2a5fa47d0a3da6b0789f4d15fa1464695f11c7e9a67199db8d236c5d2dbb770b"
PHOTO_SHA = "4ee03cb419e9954a07656a33e72776b0c41ed9c6ca970e096df5c797916daf25"
CROP_SHA = {
    "primary_lidar": "983546c17bbedcc46c0744a02c3b0a6097687ecf9f9b6cc4db8b667147ad8942",
    "evaluation_only_lidar": "6b7b309c3c851fd4298476ac3edcaf01e1740878f1619948ecbd485981ced9de",
}
CALIBRATION = {
    "column_stations_m": [36.115989685058594, 31.955835342407227, 27.924530029296875],
    "wall_depth_m": -3.625,
    "cornice_depth_m": -2.3669753074645996,
    "eave_elevation_m": 116.98999786376953,
}
NEIGHBOR_BAYS = (
    (EAST[1], (548, 642), (31.955835342407227, 27.924530029296875),
     (57, 160, 260), ((555, 56), (630, 269)), -3.575, -2.3788270950317383),
    (EAST[2], (642, 737), (27.924530029296875, 23.89237403869629),
     (55, 157, 258), ((651, 54), (728, 266)), -3.625, -2.3968372344970703),
)


def checked_file(path, digest):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Physics South photo/survey source changed: {path}")
    return path


def prepare_physics_south(scene, manifest, walls, placed, templates, observations, photo_dir,
                          *, include_neighbor_bays=False):
    source = checked_file(photo_dir / EAST[0]["photo"], PHOTO_SHA)
    inventory = read(checked_file(observations / "edges.json", SURVEY_EDGE_SHA))
    for label, digest in CROP_SHA.items():
        checked_file(photo_dir / "inward-crop" / (label + ".npz"), digest)
    edge = inventory["features"][EDGE]
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    start = np.asarray(edge["start"]) - origin[[0, 2]]
    along, normal = map(np.asarray, (edge["axis"], edge["outward"]))
    _, elevation_fit = photo_fits(CALIBRATION["column_stations_m"], CALIBRATION["eave_elevation_m"] - origin[1])

    # The cutter must share the exact native wall frame with procedural apertures.
    wall, = (row for row in walls if row["feature"] == FEATURE and row["id"] == FEATURE + "-0-2")
    frame = WallFrame.from_edge(*wall["assembly_edge_m"])
    native_shift = (start - frame.start) @ frame.outward
    if frame.along @ along < .99998 or abs(native_shift) > .12 or frame.length < 55:
        raise ValueError("Physics South's native east shell no longer supports the photo transfer")
    projected_columns = [((start + station * along) - frame.start) @ frame.along
                         for station in CALIBRATION["column_stations_m"]]
    station_fit, _ = photo_fits(projected_columns, 0)
    depth_factor = normal @ frame.outward
    survey_mid = start + np.mean(CALIBRATION["column_stations_m"][:2]) * along
    shift = (survey_mid - frame.start) @ frame.outward
    local_calibration = {
        role: CALIBRATION[role] * depth_factor + shift for role in ("wall_depth_m", "cornice_depth_m")
    }
    meshes, scope, polygons = bay_geometry(frame, station_fit, elevation_fit, EAST[0]["components"],
                                           local_calibration, existing_depth=0)
    parts = [meshes]
    scopes = [scope]
    bays = [dict(name="East bay A", bounds=list(scope.bounds))]
    if include_neighbor_bays:
        for trace, columns_px, stations, row_px, scope_px, backing, cornice in NEIGHBOR_BAYS:
            native_columns = [((start + s * along) - frame.start) @ frame.along for s in stations]
            fit_x = np.polyfit(columns_px, native_columns, 1)
            eave_px, upper_sill_px, lower_sill_px = row_px
            slope = -(15 * .3048) / (lower_sill_px - upper_sill_px)
            fit_y = [slope, CALIBRATION["eave_elevation_m"] - origin[1] - eave_px * slope]
            neighbor_mid = start + np.mean(stations) * along
            neighbor_shift = (neighbor_mid - frame.start) @ frame.outward
            local = dict(wall_depth_m=backing*depth_factor + neighbor_shift,
                         cornice_depth_m=cornice*depth_factor + neighbor_shift)
            detail, mask, faces = bay_geometry(frame, fit_x, fit_y, trace["components"], local,
                                                existing_depth=0, scope_pixels=scope_px)
            parts.append(detail)
            scopes.append(mask)
            bays.append(dict(name=trace["name"], bounds=list(mask.bounds), columns_px=columns_px,
                             columns_station_m=stations, wall_depth_m=backing, cornice_depth_m=cornice,
                             components={name: list(shape.bounds) for name, shape in faces.items()}))
    painted_area = union_all(scopes)
    if abs(painted_area.area - sum(mask.area for mask in scopes)) > 1e-6:
        raise ValueError("Physics South photo wall patches overlap")
    feature, piece, _ = wall["id"].rsplit("-", 2)
    prefix = f"{wall['tile']}_{feature}_{piece}_"
    host, = (node for node in scene.graph.nodes_geometry
             if node.startswith(prefix) and node.endswith("_building"))
    pose, key = scene.graph[host]
    cutters = [(frame, scopes, STRtree(scopes))]
    _, cut = cut_openings(scene.geometry[key], pose, cutters)
    if abs(cut - painted_area.area) > .002 * painted_area.area:
        raise ValueError(f"Physics South aperture covers {cut:.3f} of {painted_area.area:.3f} m² of uncut native wall")

    remove = set()
    shortened = []
    straddling = {}
    for module in placed:
        if module["wall"] != wall["id"]:
            continue
        x, y, _ = frame.project([module["xyz"]])[0]
        bounds = templates[module["kit"]].bounds[:, :2]
        scaled = bounds * [module.get("widthScale", 1), module.get("heightScale", 1)] + [x, y]
        module_box = box(*scaled.ravel())
        matching = [mask for mask in scopes if mask.intersection(module_box).area > .002]
        if not matching:
            continue
        uncovered = module_box.difference(painted_area).area
        if uncovered <= .002:
            remove.add(module["id"])
            continue
        # Preserve the lower procedural sash when only its top molding touches
        # the photo replacement. The later recess pass uses this same scale.
        sy0 = min(mask.bounds[1] for mask in matching)
        sx0, _, sx1, _ = matching[0].bounds
        mx0, my0, mx1, my1 = module_box.bounds
        below = my0 < sy0 < my1
        can_shorten = below and (include_neighbor_bays or sx0 <= mx0 <= mx1 <= sx1)
        if not can_shorten and not include_neighbor_bays:
            raise ValueError(f"Physics South photo scope straddles module {module['id']}")
        alternate = templates.get(DETAIL_PREFIX + module["kit"], templates[module["kit"]])
        highest = max(bounds[1, 1], alternate.bounds[1, 1])
        new_scale = (sy0-.004-my0) / (highest-bounds[0, 1])
        if can_shorten and new_scale >= .8 * module.get("heightScale", 1):
            module["heightScale"] = float(new_scale)
            module["xyz"][1] = float(my0 - bounds[0, 1] * new_scale)
            shortened.append(module["id"])
        elif include_neighbor_bays:
            remove.add(module["id"])
            straddling[module["id"]] = float(uncovered/module_box.area)
        else:
            raise ValueError(f"Physics South would substantially shorten module {module['id']}")
    placed[:] = [module for module in placed if module["id"] not in remove]
    triangles = {}
    for role in meshes:
        mesh = trimesh.util.concatenate([part[role] for part in parts])
        name = prefix + "ground_photo_" + role
        scene.add_geometry(metric_uv(mesh, role, facade_detail=role == "stucco"), node_name=name, geom_name=name)
        triangles[role] = len(mesh.faces)
    return prefix, cutters, dict(
        feature=FEATURE, edge=EDGE, wall=wall["id"], photo=PHOTO, local_source=source.name,
        photo_sha256=PHOTO_SHA, survey_edge_sha256=SURVEY_EDGE_SHA, inward_crops_sha256=CROP_SHA,
        story_dimensions=PEER_SECTION, calibration=CALIBRATION,
        scope_bounds_native_station_elevation_m=list(scope.bounds),
        traced_bounds_native_station_elevation_m={name: list(shape.bounds) for name, shape in polygons.items()},
        replaced_wall_m2=painted_area.area, prior_modules_removed=len(remove), removed_module_ids=sorted(remove),
        shortened_under_patch=shortened, straddling_modules_removed=straddling,
        mesh_triangles=triangles, bays=bays, windows=4*len(bays), sill_bands=2*len(bays),
        limits="Window proportions follow the ground image. Reveal depth, trim projection, and finish color are estimates.",
    )
