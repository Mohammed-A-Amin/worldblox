"""Calibrate one photo-traced Physics South bay and test its native export offline."""

import argparse
from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np
from shapely import STRtree, box
import trimesh

from audit_native_walls import native_walls, once, read, read_manifest
from facade_detail import cut_openings
from worldblox.architectural_facade import WallFrame, panel, relief, returns
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.studio_preview import pack_compiled_region


FEATURE = "w874446648"
EDGE = "w24024500-e0001"
PEER_SECTION = "https://peer.berkeley.edu/sites/default/files/0221_22-24_october_2002_toba_japan.pdf#page=211"
PHOTO = "https://commons.wikimedia.org/wiki/File:LeConte_Hall_(Berkeley,_CA).jpg"


def survey_crops(manifest, observations, sources, cache, destination):
    # Reuse the frozen survey extractor with its three-metre swath recentered
    # inward. The regular inventory stops inside the colonnade, before the wall.
    sys.path.append(str(Path(__file__).resolve().parents[1] / "eave-edges"))
    from points import extract

    inventory = read(observations / "edges.json")
    source = read(sources)
    if source["map"]["responses_sha256"] != inventory["map"]:
        raise ValueError("Physics facade sources and map inventory disagree")
    for label, entry in inventory["flights"].items():
        if entry["snapshot_manifest_sha256"] != source["survey"][label]["snapshot_manifest_sha256"]:
            raise ValueError(f"Physics source snapshot changed: {label}")
    edge = inventory["features"][EDGE]
    start, axis, normal = (np.asarray(edge[key]) for key in ("start", "axis", "outward"))
    inward = start - 3 * normal
    points = np.array([inward + station * axis + offset * normal
                       for station in [12, 46] for offset in [-3, 3]])
    crop = {**edge, "start": inward.tolist(), "bounds": [*points.min(axis=0), *points.max(axis=0)]}
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    extract("berkeley", cache, destination, selection=(grid, {EDGE: crop}, {"inward_recenter_m": 3}, source))
    values = []
    for label in ("primary_lidar", "evaluation_only_lidar"):
        with np.load(destination / (label + ".npz"), allow_pickle=False) as arrays:
            points = arrays[EDGE]
        points[:, 1] -= 3
        values.append(points[(points[:, 3] == 6) | ((points[:, 4] == 1) & (points[:, 5] == 1))])
    return edge, *values


def calibrate(primary):
    station, depth, height = primary[:, :3].T
    column_samples = (depth >= -3.2) & (depth <= -2.55) & (height >= 108) & (height <= 113.5)
    columns = []
    for approx in (36, 32, 28):
        values = station[column_samples & (abs(station - approx) < .65)]
        if len(values) < 30:
            raise ValueError(f"Physics column at {approx} m is missing primary survey support")
        columns.append(float(np.median(values)))
    x_fit, _ = photo_fits(columns, 0)
    third_column_error = float(abs(np.polyval(x_fit, 642) - columns[2]))
    if third_column_error > .35:
        raise ValueError("The next photographed column does not agree with local placement")
    inside = (station >= columns[1] + .40) & (station <= columns[0] - .40)
    cornice = primary[inside & (depth >= -2.55) & (depth <= -2.00) & (height >= 116.83) & (height <= 117.15)]
    band = inside & (depth >= -4.45) & (depth <= -3.15) & (height >= 106.4) & (height <= 113.5)
    counts, edges = np.histogram(depth[band], bins=np.arange(-4.45, -3.12, .05))
    if len(cornice) < 50 or counts.max() < 12:
        raise ValueError("The central facade lacks sufficient primary eave or wall returns")
    mode = counts.argmax()
    wall = float((edges[mode] + edges[mode + 1]) / 2)
    eave_height = float(np.median(cornice[:, 2]))
    cornice_depth = float(np.median(cornice[:, 1]))
    x_fit, y_fit = photo_fits(columns, eave_height)
    return x_fit, y_fit, dict(column_stations_m=columns, third_column_error_m=third_column_error,
                             wall_depth_m=wall, eave_elevation_m=eave_height, cornice_depth_m=cornice_depth,
                             primary_cornice_returns=len(cornice), primary_wall_mode_bin_returns=int(counts.max()))


def photo_fits(columns, eave_height):
    # The same sill profile repeats on adjacent 15-foot stories in the PEER report.
    y_slope = -(15 * .3048) / (262 - 163)
    return np.polyfit([457, 548], columns[:2], 1), np.array([y_slope, eave_height - 60 * y_slope])


def bay_geometry(frame, x_fit, y_fit, components, estimate, *, existing_depth,
                 scope_pixels=((463, 59), (538, 269))):
    def shape(pixels):
        pixels = np.asarray(pixels)
        x = np.polyval(x_fit, pixels[:, 0])
        y = np.polyval(y_fit, pixels[:, 1])
        return box(x.min(), y.min(), x.max(), y.max())

    scope = shape(scope_pixels)
    polygons = {name: shape(px) for name, px in components.items()}
    wall, eave_depth = estimate["wall_depth_m"], estimate["cornice_depth_m"]
    openings = [dict(kind="window", mouth=polygon, back_depth=wall-.16)
                for name, polygon in polygons.items() if "sash" in name]
    parts = relief(frame, scope, openings, face_depth=wall, back_depth=existing_depth, wall_role="stucco")
    x0, _, x1, y1 = scope.bounds
    fascia = box(x0, y1-.31, x1, y1)
    strips = [(fascia, eave_depth), *[(polygon, wall+.11) for name, polygon in polygons.items() if "sill" in name]]
    detail = [parts["stucco"]]
    for strip, outer in strips:
        detail.extend((panel(frame, strip, outer, "stucco"), returns(frame, strip.exterior.coords, outer, wall, "stucco")))
    parts["stucco"] = trimesh.util.concatenate(detail)
    return parts, scope, polygons


def run(build, observations, sources, photo_dir, cache):
    trace_record = read(photo_dir / "ground-photo-facade-traces.json")
    if trace_record["map_feature"] != FEATURE:
        raise ValueError("Ground-photo traces use the wrong physics building")
    trace, = (row for row in trace_record["patches"] if row["face_patch"] == "East bay A")
    with (photo_dir / trace["source_image"]).open("rb") as file:
        if file_digest(file, "sha1").hexdigest() != trace["source_sha1"]:
            raise ValueError("East bay trace does not match its photo")
        file.seek(0)
        photo_sha256 = file_digest(file, "sha256").hexdigest()
    manifest = read_manifest(build)
    edge, primary, held = survey_crops(manifest, observations, sources, cache, photo_dir / "inward-crop")
    feature, = (item for item in manifest["features"] if item["id"] == FEATURE and item["name"] == "Physics South")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    scale = manifest["meters_per_stud"]
    baseline = native_walls(once(build), {FEATURE}, origin, scale, include_modules=False)[0][FEATURE]
    start, axis = (np.asarray(edge[key]) for key in ("start", "axis"))
    frame = WallFrame.from_edge(start, start + edge["length_m"] * axis)
    x_fit, y_fit, estimate = calibrate(primary)
    parts, scope, polygons = bay_geometry(frame, x_fit, y_fit, trace["component_pixels_tl_tr_br_bl"],
                                          estimate, existing_depth=.06)
    skin, removed = cut_openings(baseline, np.eye(4), [(frame, [scope], STRtree([scope]))])
    if removed < .65 * scope.area or removed > 1.001 * scope.area:
        raise ValueError(f"Candidate could not be attached to the existing native shell: {removed:.3f} m²")
    scene = trimesh.Scene()
    prefix = f'{feature["owner"]}_{FEATURE}_0_'
    nodes = {prefix + "0_0_building": skin, prefix + "1_0_building-wall-finish": parts["stucco"],
             prefix + "ground_photo_glass": parts["glass"], prefix + "ground_photo_metal": parts["metal"]}
    for node, mesh in nodes.items():
        scene.add_geometry(mesh.copy().apply_translation(-origin), node_name=node, geom_name=node)
    place = photo_dir / "Physics South east bay candidate.rbxlx"
    native = pack_compiled_region(scene, place, photo_sha256)
    emitted = native_walls(place, {FEATURE}, origin, scale, include_modules=False)[0][FEATURE]
    if len(emitted.faces) != sum(len(mesh.faces) for mesh in nodes.values()):
        raise ValueError("Native payload changed the facade candidate triangle count")
    s, d, z = held[:, :3].T
    x0, y0, x1, y1 = scope.bounds
    eave_controls = (s >= x0+.03) & (s <= x1-.03) & (d >= -2.55) & (d <= -2.) & (z >= 116.83) & (z <= 117.15)
    points = frame.position(np.column_stack((s[eave_controls], z[eave_controls])), d[eave_controls])
    if not len(points):
        raise ValueError("The older flight has no controls for the candidate eave")
    distance = [trimesh.proximity.closest_point(mesh, points)[1] for mesh in (baseline, emitted)]
    write_json(photo_dir / "physics-south-native-candidate.json", dict(
        feature=FEATURE, edge=EDGE, photo=PHOTO, PEER_story_dimensions=PEER_SECTION,
        registration=estimate, scope_station_elevation_m=list(scope.bounds),
        traced_bounds_station_elevation_m={name: list(polygon.bounds) for name, polygon in polygons.items()},
        cut_native_wall_m2=float(removed), emitted_triangles=len(emitted.faces), native_chunks=len(native["meshes"]),
        earlier_flight_eave_samples=len(points), paired_eave_mae_m=[float(d.mean()) for d in distance],
        earlier_flight_recessed_wall_samples=int(((s >= x0) & (s <= x1) & (d < -3.15) & (z >= y0) & (z < y1-.5)).sum()),
        native_candidate=str(place),
        limits="Four photographed sash outlines and two sills. Eave and columns locate the bay. Wall depth is a primary-flight mode behind the columns. No exact glazing depth, mullion grid, current paint, or independent lower facade verification. The narrow candidate omits general facade modules and is not a campus replacement."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "observations", "sources", "photo_dir", "cache"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
