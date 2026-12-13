"""Compile and verify the two adjacent ground-photo bays in isolation."""

import base64
import json
from pathlib import Path

import numpy as np
from shapely import STRtree, box, union_all
import trimesh

from audit_native_walls import geometry_columns, native_walls, once, read_manifest, streamed_values
from facade_detail import cut_openings
from grade_physics_east_bay import EDGE, FEATURE, PEER_SECTION, PHOTO
from ground_photo_facades import merge_photo_cut
from measure_physics_facades import EAST
from native_physics_south import CROP_SHA, PHOTO_SHA, SURVEY_EDGE_SHA, checked_file
from worldblox.architectural_facade import WallFrame, panel, relief, returns
from worldblox.architectural_materials import metric_uv
from worldblox.export import write_json
from worldblox.studio_preview import pack_compiled_region


BUILD = Path("build/berkeley-campus-detail/refined")
OLD = Path("build/berkeley-campus-detail/area-reviews/31")
NEW = Path(__file__).resolve().parent
SURVEY = Path("build/wall-observability/edges.json")
COLONNADE = [
    (EAST[1], [548, 642, 737], [32, 28, 24], [57, 160, 260], [555, 56, 630, 269]),
    (EAST[2], [642, 737, 827], [28, 24, 20], [55, 157, 258], [651, 54, 728, 266]),
]


def points(name):
    path = checked_file(OLD / "inward-crop" / (name + ".npz"), CROP_SHA[name])
    with np.load(path, allow_pickle=False) as array:
        cloud = array[EDGE]
    cloud[:, 1] -= 3
    return cloud[(cloud[:, 3] == 6) | ((cloud[:, 4] == 1) & (cloud[:, 5] == 1))][:, :3]


def cornice_returns(cloud, left, right):
    station, depth, height = cloud.T
    within_scope = (station >= left) & (station <= right)
    return cloud[within_scope & (depth >= -2.55) & (depth <= -2) & (height >= 116.83) & (height <= 117.15)]


def measured_patch(spec, primary, held, frame):
    trace, column_px, approx_stations, heights_px, [left_px, top_px, right_px, bottom_px] = spec
    station, depth, height = primary.T
    clean_columns = (depth >= -3.2) & (depth <= -2.55) & (height >= 108) & (height <= 113.5)
    column_samples = [station[clean_columns & (abs(station - value) < .65)] for value in approx_stations]
    if any(len(values) < 30 for values in column_samples):
        raise ValueError(f"Insufficient survey column support for {trace['name']}")
    column_stations = [float(np.median(values)) for values in column_samples]
    x_fit = np.polyfit(column_px[:2], column_stations[:2], 1)
    third_error = abs(np.polyval(x_fit, column_px[2]) - column_stations[-1])
    if third_error > .35:
        raise ValueError(f"The third column control failed for {trace['name']}")
    left, right = sorted(np.polyval(x_fit, [left_px, right_px]))
    primary_top = cornice_returns(primary, left, right)
    if len(primary_top) < 50:
        raise ValueError(f"Insufficient primary cornice fit for {trace['name']}")
    top = float(np.median(primary_top[:, 2]))
    fascia = float(np.median(primary_top[:, 1]))
    slope = -(15 * .3048) / (heights_px[2] - heights_px[1])
    y_fit = [slope, top - heights_px[0] * slope]
    wall_band = (station >= left) & (station <= right) & (height >= 106.4) & (height <= 113.5)
    counts, edges = np.histogram(depth[wall_band], bins=np.arange(-4.45, -3.12, .05))
    mode = counts.argmax()
    wall_depth = float((edges[mode] + edges[mode + 1]) / 2)
    if counts[mode] < 12:
        raise ValueError(f"Insufficient primary wall fit for {trace['name']}")

    def map_photo(pixels):
        x, y = np.asarray(pixels).T
        mapped_x, mapped_y = np.polyval(x_fit, x), np.polyval(y_fit, y)
        return box(mapped_x.min(), mapped_y.min(), mapped_x.max(), mapped_y.max())

    scope = map_photo([(left_px, top_px), (right_px, bottom_px)])
    mouths = {name: map_photo(corners) for name, corners in trace["components"].items()}
    openings = [dict(kind="window", mouth=shape, back_depth=wall_depth-.16)
                for name, shape in mouths.items() if "sash" in name]
    parts = relief(frame, scope, openings, face_depth=wall_depth, back_depth=.06, wall_role="stucco")
    cornice = box(left, scope.bounds[3]-.31, right, scope.bounds[3])
    projecting = [(cornice, fascia), *[(shape, wall_depth+.11) for name, shape in mouths.items() if "sill" in name]]
    stucco = [parts["stucco"]]
    for shape, face in projecting:
        stucco.extend((panel(frame, shape, face, "stucco"), returns(frame, shape.exterior.coords, face, wall_depth, "stucco")))
    parts["stucco"] = trimesh.util.concatenate(stucco)
    older_top = cornice_returns(held, left+.03, right-.03)
    if not len(older_top):
        raise ValueError(f"No older-flight cornice control for {trace['name']}")
    controls = frame.position(older_top[:, [0, 2]], older_top[:, 1])
    older_scope = (held[:, 0] >= left) & (held[:, 0] <= right) & (held[:, 1] < -3.15)
    older_scope &= (held[:, 2] >= scope.bounds[1]) & (held[:, 2] <= scope.bounds[3]-.50)
    sash_heights = [item["mouth"].bounds[3] for item in openings]
    older_sash_band = older_scope & (held[:, 2] <= max(sash_heights))
    return scope, parts, controls, dict(
        name=trace["name"], station_elevation_bounds_m=list(scope.bounds),
        column_control_pixels=column_px, column_control_stations_m=column_stations,
        primary_column_returns=[len(samples) for samples in column_samples],
        withheld_primary_column_error_m=float(third_error),
        wall_depth_m=wall_depth, primary_wall_mode_returns=int(counts[mode]),
        cornice_depth_m=fascia, cornice_elevation_m=top, primary_cornice_returns=len(primary_top),
        earlier_flight_cornice_returns=len(controls), earlier_flight_recessed_returns=int(older_scope.sum()),
        earlier_flight_sash_band_returns=int(older_sash_band.sum()),
        mouth_station_elevation_bounds_m={name: list(shape.bounds) for name, shape in mouths.items()},
    )


def uncut_shell(place, origin, scale):
    [(_, raw)] = streamed_values(place, {"manifest"})
    meta = json.loads(raw)
    [info] = [row for row in meta["meshes"] if row["node"].startswith("Collision-") and FEATURE in row["node"]]
    chunks = sorted(streamed_values(place, {"Geometry"}, keys={info["key"]}))
    blob = base64.b64decode("".join(value for _, value in chunks), validate=True)
    vertices = (geometry_columns(info, blob)[0].reshape(-1, 3) + info["center"]) * scale + origin
    return trimesh.Trimesh(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3), process=False)


def run():
    checked_file(OLD / EAST[0]["photo"], PHOTO_SHA)
    inventory = json.loads(checked_file(SURVEY, SURVEY_EDGE_SHA).read_bytes())
    edge = inventory["features"][EDGE]
    start, along = map(np.asarray, (edge["start"], edge["axis"]))
    frame = WallFrame.from_edge(start, start + edge["length_m"] * along)
    primary, held = map(points, ("primary_lidar", "evaluation_only_lidar"))
    patches = [measured_patch(spec, primary, held, frame) for spec in COLONNADE]
    manifest, baseline_place = read_manifest(BUILD), once(BUILD)
    origin, scale = np.asarray(manifest["assembled_origin_east_up_south_m"]), manifest["meters_per_stud"]
    shell = uncut_shell(baseline_place, origin, scale)
    prior = json.loads((OLD / "physics-south-native-candidate.json").read_text())
    scopes = [scope for scope, _, _, _ in patches]
    joined = []
    for scope in [box(*prior["scope_station_elevation_m"]), *scopes]:
        merge_photo_cut(joined, [(frame, [scope], STRtree([scope]))])
    if len(joined) != 1 or len(joined[0][1]) != 3:
        raise ValueError("Three photo scopes did not share a single wall cut")
    _, shared_area = cut_openings(shell, np.eye(4), joined)
    expected_area = union_all(joined[0][1]).area
    if not np.isclose(shared_area, expected_area, atol=1e-5):
        raise ValueError("The combined same-plane cut did not cover all three scopes")
    skin, cut = cut_openings(shell, np.eye(4), [(frame, scopes, STRtree(scopes))])
    if not np.isclose(cut, union_all(scopes).area, atol=1e-5):
        raise ValueError("Neighbor patch band is unsupported on the host")
    prefix = "r02_c06_" + FEATURE + "_0_"
    scene = trimesh.Scene()
    scene.add_geometry(skin.copy().apply_translation(-origin), node_name=prefix + "0_0_building")
    detail_faces = {}
    for material in patches[0][1]:
        parts = trimesh.util.concatenate([parts[material] for _, parts, _, _ in patches])
        mesh = metric_uv(parts.apply_translation(-origin), material, facade_detail=material == "stucco")
        scene.add_geometry(mesh, node_name=prefix + "ground_photo_" + material)
        detail_faces[material] = len(mesh.faces)
    place = NEW / "Physics South adjacent bays candidate.rbxlx"
    native = pack_compiled_region(scene, place, PHOTO_SHA)
    emitted = native_walls(place, {FEATURE}, origin, scale, include_modules=False)[0][FEATURE]
    if len(emitted.faces) != len(skin.faces) + sum(detail_faces.values()):
        raise ValueError("Native package lost physics facade triangles")
    report = []
    for _, _, controls, receipt in patches:
        errors = [float(trimesh.proximity.closest_point(model, controls)[1].mean()) for model in [shell, emitted]]
        if errors[1] >= errors[0]:
            raise ValueError(f"The earlier cornice does not favor {receipt['name']}")
        report.append({**receipt, "paired_cornice_mae_m": errors})
    write_json(NEW / "neighbor-bays-grade.json", dict(
        photo=PHOTO, photo_sha256=PHOTO_SHA, survey_edge_sha256=SURVEY_EDGE_SHA, crop_sha256=CROP_SHA,
        story_height_source=PEER_SECTION, site=FEATURE, edge=EDGE, bay_fit=report,
        shared_abc_cut_m2=float(shared_area), two_bay_cut_m2=float(cut),
        detail_triangles=detail_faces, native_chunks=len(native["meshes"]),
        emitted_triangles=len(emitted.faces), native_candidate=place.name,
        limits="Isolated visual-shell candidate. Whole campus still uses the prior bay A adapter. Sparse independent cornice samples, with no independently observed window positions or trim depths in these two bays."))


if __name__ == "__main__":
    run()
