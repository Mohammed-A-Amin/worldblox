"""Replay the frozen Hilgard archive against the current packed wall."""
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "research/berkeley/automatic-openings"),
    str(ROOT / "research/berkeley/accuracy-pilot"),
]
import archival_scale as archive
import benchmark_native as native
import worldblox.mapdata as mapdata

HOST = Path("build/berkeley-campus-detail/ground-photo-final")
CACHE = Path("build/automatic-openings")
OWNER = "w24025040"


def read_cached_map(url, cache_dir, sources):
    """Replay only the existing cache and avoid writing to the shared directory."""
    from hashlib import sha256
    path = cache_dir / (sha256(url.encode()).hexdigest()[:24] + ".json")
    raw = path.read_bytes()
    sources[url] = sha256(raw).hexdigest()
    return json.loads(raw)["elements"]


def main():
    mapdata._read = read_cached_map
    replay = archive.audit(
        CACHE / "historic-plan.png", CACHE / "hilgard-public-report.pdf",
        CACHE / "hilgard-historic-issue.pdf",
    )
    baseline = native.read(archive.HERE / "archival-results.json")
    assert replay["input_sha256"] == baseline["input_sha256"]
    for section in ("rows_by_photo", "gis_control_errors_m", "two_view_agreement"):
        assert np.allclose(
            numbers(replay[section]), numbers(baseline[section]), atol=1e-6, rtol=0,
        ), section
    assert abs(replay["bay_pitch_median_m"] - baseline["bay_pitch_median_m"]) < 1e-6

    buildings, _, _ = mapdata.load_map(archive.Grid(), Path(".cache/osm"))
    boundary = np.array(next(p for key, p, _ in buildings if key == OWNER).exterior.coords)
    config = native.read(archive.HERE / "archival-registration.json")
    fit = config["fit_plan_xy_to_osm_vertex"]
    matrix, translation = archive.similarity(
        np.array([p for p, _ in fit]), boundary[[k for _, k in fit]],
    )
    band = config["pier_band"]
    pier_x = np.array(replay["historic_west_colonnade_pier_x_px"])
    plan_xy = np.column_stack([
        pier_x, band["start_y"] + (pier_x - band["x_range"][0]) * band["slope"],
    ])
    piers = plan_xy @ matrix + translation
    portal = (piers[5] + piers[6]) / 2
    a, b = boundary[[4, 5]]
    tangent = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-tangent[1], tangent[0]])

    place = native.once(HOST)
    with place.open("rb") as stream:
        host_hash = file_digest(stream, "sha256").hexdigest()
    packed, placements, blobs, _, _ = native.load_place(place)
    scale = packed["metersPerStud"]
    assert scale == 0.28
    origin = np.array(native.read(HOST / "Rebuilt/geometry/manifest.json")[
        "assembled_origin_east_up_south_m"
    ])
    wall, = [e for e in packed["meshes"] if OWNER in e["node"] and e["node"].endswith("-wall-finish")]
    xyz = (native.geometry_columns(wall, blobs[wall["key"]])[0] + wall["center"]) * scale + origin
    station = ((xyz - [a[0], 0, a[1]])[:, :, [0, 2]]) @ tangent
    depth = (xyz[:, :, [0, 2]] - a) @ normal
    west_faces = (np.max(abs(depth), axis=1) < 0.02) & (
        np.ptp(xyz[:, :, 1], axis=1) > 0.1
    ) & (np.ptp(station, axis=1) > 0.1)
    assert west_faces.any(), "No native west plane at mapped shoulders"
    modules = [m for m in placements["modules"] if OWNER in m.get("wall", "")]
    assert modules
    result = {
        "host": str(place), "host_sha256": host_hash, "meters_per_stud": scale,
        "origin_east_up_south_m": origin.tolist(),
        "archive_plan_matrix_row_vector_east_south_m_per_px": matrix.tolist(),
        "archive_plan_translation_east_south_m": translation.tolist(),
        "archive_portal_projection_east_south_m": portal.tolist(),
        "archive_pier_scanline_signed_native_plane_offsets_m": ((piers - a) @ normal).tolist(),
        "native_west_station_origin_east_south_m": a.tolist(),
        "native_west_station_axis_east_south": tangent.tolist(),
        "native_west_left_normal_east_south": normal.tolist(),
        "native_west_span_m": float(np.linalg.norm(b - a)),
        "native_wall_node": wall["node"],
        "native_near_plane_face_count": int(west_faces.sum()),
        "native_near_plane_station_range_m": extrema(station[west_faces]),
        "native_near_plane_height_range_m": extrema(xyz[west_faces, :, 1]),
        "native_near_plane_offset_range_m": extrema(depth[west_faces]),
        "native_modules_by_wall": dict(Counter(m["wall"] for m in modules)),
        "native_modules": modules,
        "replayed_archive": replay,
    }
    (HERE / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")


def extrema(values):
    return [float(np.min(values)), float(np.max(values))]


def numbers(value):
    if isinstance(value, list):
        return [n for item in value for n in numbers(item)]
    if isinstance(value, dict):
        return [n for key in sorted(value) for n in numbers(value[key])]
    return [value] if isinstance(value, (int, float)) else []


if __name__ == "__main__":
    main()
