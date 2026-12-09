"""Fit recorded ground-photo openings to a source-matched metric wall."""

from collections import defaultdict
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import shapely
from shapely import STRtree, box
import trimesh

from worldblox.architectural_facade import WallFrame, panel, returns
from worldblox.architectural_materials import metric_uv


BANCROFT = Path(__file__).with_name("bancroft-east-photo.json")
BANCROFT_ATTIC = Path(__file__).with_name("bancroft-attic-photo.json")


def calibrated_plane(record):
    """Fit a near-frontal view using independent horizontal and vertical controls."""
    fits = []
    for axis in ("horizontal", "vertical"):
        controls = record[axis + "_controls"]
        pixel = np.array([point["pixel"] for point in controls])
        meters = np.array([point["meters"] for point in controls])
        if len(np.unique(pixel)) < 2:
            raise ValueError(f"Ground photo needs two distinct {axis} controls")
        slope, intercept = np.polyfit(pixel, meters, 1)
        if slope >= 0:
            raise ValueError(f"Unexpected orientation for {axis} photo coordinates")
        fits.append((slope, intercept))
    sx, sy = (fit[0] for fit in fits)
    if not .90 <= sx / sy <= 1.10:
        raise ValueError("Ground-photo scales differ too much for frontal registration")
    held_out = [
        {**row, "error_m": abs(np.polyval(fits[1], row["pixel"]) - row["meters"])}
        for row in record["held_out_checks"]
    ]
    if any(row["error_m"] > .30 for row in held_out):
        raise ValueError("Ground photo fails independent control check")
    return fits, held_out


def register_oblique(record):
    """Transfer window widths and stations hidden by foliage in the frontal photo."""
    controls = np.asarray(record["shared_controls_secondary_to_primary_px"], dtype=float)
    x = (controls[:, 0]-900)/1000
    y = controls[:, 1]
    numerator, offset, perspective = np.linalg.lstsq(np.c_[x, np.ones(len(x)), -x*y], y, rcond=None)[0]
    def project(pixels):
        x = (np.asarray(pixels)-900)/1000
        scale = perspective*x+1
        if np.any(scale < .5):
            raise ValueError("Oblique photo transfer is unstable")
        return (numerator*x+offset)/scale
    residual = abs(project(controls[:, 0])-y)
    if residual.max() > 5:
        raise ValueError("Oblique photo windows do not register to the frontal view")
    openings = {row: project(bounds).tolist() for row, bounds in record["unobscured_windows_by_row"].items()}
    return openings, {"control_mean_residual_px": float(residual.mean()),
                      "control_max_residual_px": float(residual.max()), "window_count": sum(map(len, openings.values()))}


def metric_shape(pixels, fits, origin_y):
    x0, y0, x1, y1 = pixels
    station = np.sort(np.polyval(fits[0], [x0, x1]))
    height = np.sort(np.polyval(fits[1], [y0, y1])) - origin_y
    return box(station[0], height[0], station[1], height[1])


def rectangular_block(frame, shape, front, back, material):
    return (panel(frame, shape, front, material),
            returns(frame, shape.exterior.coords, front, back, material))


def recorded_geometry(record, edge, origin):
    """Create the local wall, glass, reveals, mullions and entrance surround."""
    fits, checks = calibrated_plane(record)
    start = np.asarray(edge["start"]) - origin[[0, 2]]
    end = start + np.asarray(edge["axis"]) * edge["length_m"]
    frame = WallFrame.from_edge(start, end)
    scope = metric_shape(record["scope_px"], fits, origin[1])
    depth = record["wall_depth_m"]
    joinery = []
    secondary, transfer = {}, None
    if "secondary_oblique" in record:
        secondary, transfer = register_oblique(record["secondary_oblique"])
    for row in record["windows"]:
        front = list(zip(row["left_px"], row["right_px"], strict=True))
        for left, right in [*secondary.get(row["row"], ()), *front]:
            mouth = metric_shape([left, row["top_px"], right, row["bottom_px"]], fits, origin[1])
            joinery.append(dict(kind="window", mouth=mouth, finish="glass",
                                back_depth=depth-.20, vertical=row["vertical_dividers"],
                                horizontal=row["horizontal_dividers"]))
    has_door = "door_px" in record
    if has_door:
        door = metric_shape(record["door_px"], fits, origin[1])
        joinery.append(dict(kind="door", mouth=door, back_depth=depth-.28, finish="wood"))
    mouths = [joint["mouth"] for joint in joinery]
    if not all(scope.covers(mouth) for mouth in mouths):
        raise ValueError("Ground-photo openings leave their source-supported wall area")
    if abs(shapely.union_all(mouths).area - sum(mouth.area for mouth in mouths)) > .001:
        raise ValueError("Ground-photo openings overlap")
    wall = "granite"
    parts = defaultdict(list)
    shell = scope.difference(shapely.union_all(mouths))
    parts[wall].append(panel(frame, shell, depth, wall))
    parts[wall].append(returns(frame, scope.exterior.coords, depth, 0, wall))
    for joint in joinery:
        x0, y0, x1, y1 = joint["mouth"].bounds
        rear = joint["back_depth"]
        parts[wall].append(returns(frame, joint["mouth"].exterior.coords, depth, rear, wall))
        parts[joint["finish"]].append(panel(frame, joint["mouth"], rear, joint["finish"]))
        if joint["kind"] == "window":
            # The replacement sash follows the photographed three-column grid.
            for fraction in joint["vertical"]:
                x = x0 + (x1-x0)*fraction
                parts["metal"].append(panel(frame, box(x-.013, y0, x+.013, y1), rear+.012, "metal"))
            for fraction in joint["horizontal"]:
                y = y0 + (y1-y0)*fraction
                parts["metal"].append(panel(frame, box(x0, y-.012, x1, y+.012), rear+.012, "metal"))
            sill = box(x0-.05, y0-.045, x1+.05, y0+.012)
            parts[wall].extend(rectangular_block(frame, sill, depth+.085, depth-.015, wall))
        else:
            left, right = x0+.12, x1-.12
            glass = box(left, y0+.65, right, y1-.14)
            parts["glass"].append(panel(frame, glass, rear+.012, "glass"))
            center = (x0+x1)/2
            parts["wood"].append(panel(frame, box(center-.035, y0, center+.035, y1), rear+.025, "wood"))
            transom = y1-.76
            parts["wood"].append(panel(frame, box(x0, transom-.046, x1, transom+.046), rear+.025, "wood"))
    for row in [*record.get("cornice_px", ()), *record.get("door_trim_px", ())]:
        shape = metric_shape(row["bounds"], fits, origin[1])
        parts[wall].extend(rectangular_block(frame, shape, row["outer_depth_m"], depth-.018, wall))
    meshes = {}
    for role, items in parts.items():
        meshes[role] = metric_uv(trimesh.util.concatenate(items), role, facade_detail=role == wall)
    record = {
        **record, "control_checks": checks, "oblique_registration": transfer, "replaced_wall_m2": scope.area,
        "window_count": len(joinery)-int(has_door), "door_count": int(has_door),
        "scope_station_m": [scope.bounds[0], scope.bounds[2]],
        "scope_elevation_m": [scope.bounds[1]+origin[1], scope.bounds[3]+origin[1]],
        "opening_bounds_station_elevation_m": [
            [x0, y0+origin[1], x1, y1+origin[1]]
            for x0, y0, x1, y1 in (joint["mouth"].bounds for joint in joinery)
        ],
    }
    return frame, scope, meshes, record


def prepare_ground_photo(scene, manifest, walls, placed, templates, observations, record_path=BANCROFT):
    """Attach the observed patch to its source wall and remove overlapping prior modules."""
    record = json.loads(record_path.read_text())
    edges_path = observations / "edges.json"
    with edges_path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != record["survey_edge_sha256"]:
            raise ValueError("Photographed facade needs its original surveyed wall")
    edge = json.loads(edges_path.read_text())["features"][record["edge"]]
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    frame, scope, meshes, receipt = recorded_geometry(record, edge, origin)
    matches = []
    for wall in walls:
        if wall["feature"] != record["feature"]:
            continue
        ends = np.asarray(wall["assembly_edge_m"])
        points = frame.project(np.column_stack((ends[:, 0], np.zeros(2), ends[:, 1])))
        if abs(points[:, 2]).max() < .08 and np.ptp(points[:, 0]) > .9 * frame.length:
            matches.append(wall)
    if len(matches) != 1:
        raise ValueError("Photographed facade cannot be attached to one native wall")
    wall, = matches
    feature, piece, _ = wall["id"].rsplit("-", 2)
    prefix = f"{wall['tile']}_{feature}_{piece}_"

    # Ensure the entire replacement area has a unique existing visual skin.
    from facade_detail import cut_openings
    cutters = [(frame, [scope], STRtree([scope]))]
    removed = 0.
    for node in sorted(scene.graph.nodes_geometry):
        if node.startswith(prefix) and node.endswith("_building"):
            pose, key = scene.graph[node]
            _, area = cut_openings(scene.geometry[key], pose, cutters)
            removed += area
    if abs(removed - scope.area) > .002 * scope.area:
        raise ValueError(f"Ground photo wall attachment area {removed:.3f} m² does not match {scope.area:.3f} m²")

    remove = set()
    for placement in placed:
        if placement["wall"] != wall["id"]:
            continue
        station, y, _ = frame.project([placement["xyz"]])[0]
        kit_bounds = templates[placement["kit"]].bounds[:, :2]
        bounds = kit_bounds * [placement.get("widthScale", 1), placement.get("heightScale", 1)] + [station, y]
        if scope.intersection(box(*bounds.ravel())).area > .002:
            remove.add(placement["id"])
    placed[:] = [placement for placement in placed if placement["id"] not in remove]
    section = record.get("section")
    for role, mesh in meshes.items():
        detail = f"{section}_{role}" if section else role
        name = f"{prefix}ground_photo_{detail}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    return prefix, cutters, {**receipt, "wall": wall["id"], "prior_modules_removed": len(remove),
                             "mesh_triangles": {role: len(mesh.faces) for role, mesh in meshes.items()}}

def merge_photo_cut(walls, photographed):
    """Unify cuts on one physical plane so a host triangle is retriangulated once."""
    photo_frame, scopes, _ = photographed[0]
    if abs(shapely.union_all(scopes).area - sum(scope.area for scope in scopes)) > 1e-6:
        raise ValueError("Ground-photo replacement scopes overlap")
    for index, (frame, rings, _) in enumerate(walls):
        shift = frame.start - photo_frame.start
        if np.linalg.norm(shift) > .005 or frame.along @ photo_frame.along < .99999:
            continue
        if any(ring.intersection(scope).area > 1e-6 for ring in rings for scope in scopes):
            raise ValueError("A procedural opening overlaps the ground-photo replacement")
        updated = [*rings, *scopes]
        walls[index] = (frame, updated, STRtree(updated))
        return
    walls.extend(photographed)
