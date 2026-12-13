"""Replace the verified Calvin flat roof with the survey-backed annular roof."""
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

FEATURE = "w24025046"
HOST = "r03_c08_w24025046_0_0_0_building"
ROOF = HOST + "-roof-finish"
WALL = HOST + "-wall-finish"
ORIGIN = np.array([783.0683062573597, 57.0, 405.1282866519269])
SCALE = 0.28
OVERHANG = 0.28
INNER_RADIUS = 9.8
FASCIA = 0.16
HASHES = {
    ROOF: "ba019298fc74dd4749688c837c93fd9f5414a9d128641f7761e8edd1f183df42",
    WALL: "933c60f6f7871d1d6d08264c11a0762bb0f9f9b18e35364aff9f3a76065a71d9",
}
SURVEYS = Path(__file__).resolve().parents[4] / ".cache/return-roofs-campus"


def predictors(delta):
    radius = np.linalg.norm(delta, axis=-1)
    unit = delta / np.maximum(radius[..., None], 1e-9)
    return np.column_stack((np.ones_like(radius), radius, unit))


def survey_profile(center, primary, reference):
    delta = primary[:, :2] - center
    radius = np.linalg.norm(delta, axis=1)
    annulus = (radius >= 10.5) & (radius < 18)
    coeff = np.linalg.lstsq(predictors(delta[annulus]), primary[annulus, 2], rcond=None)[0]
    central = float(np.median(primary[radius < 9, 2]))
    errors = {}
    for name, points in (("primary", primary), ("reference", reference)):
        d = points[:, :2] - center
        r = np.linalg.norm(d, axis=1)
        use = (r < 9) | ((r >= 10.5) & (r < 18))
        surface = np.where(r < 9, central, predictors(d) @ coeff)
        error = abs(points[use, 2] - surface[use])
        baseline = abs(points[use, 2] - 124.10759735107422)
        errors[name] = dict(cells=int(use.sum()), candidate_mae_m=float(error.mean()),
                            candidate_p90_m=float(np.quantile(error, .9)),
                            flat_baseline_mae_m=float(baseline.mean()))
        if error.mean() >= baseline.mean() or np.quantile(error, .9) > .55:
            raise ValueError(f"Calvin roof profile failed {name} survey")
    return coeff, central, errors


def source_positions(info, colors):
    return colors[0].astype(float) * SCALE + np.asarray(info["center"]) * SCALE + ORIGIN


def roof_geometry(old, cols, coeff, central):
    polygon = np.unique(source_positions(old, cols)[..., (0, 2)].reshape(-1, 2), axis=0)
    center = (np.asarray(old["center"])[[0, 2]] * SCALE) + ORIGIN[[0, 2]]
    delta = polygon - center
    polygon = polygon[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    fit = lambda points: predictors(points - center) @ coeff

    # Subdivide the measured wall chords, so the soffit follows the actual host.
    wall = (polygon[:, None] + (np.roll(polygon, -1, axis=0) - polygon)[:, None]
            * np.arange(4)[None, :, None] / 4).reshape(-1, 2)
    directions = wall - center
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    outer = wall + directions * OVERHANG
    back = wall - directions * .12
    inner = center + directions * INNER_RADIUS
    xyz = lambda xz, y: np.column_stack((xz[:, 0], np.broadcast_to(y, len(xz)), xz[:, 1]))
    upper = xyz(outer, fit(outer))
    outer_bottom = xyz(outer, fit(outer) - FASCIA)
    back_bottom = xyz(back, fit(back) - FASCIA)
    crest = xyz(inner, fit(inner))
    court = xyz(inner, central)
    faces, colors = [], []

    def add(triangles, color):
        faces.extend(triangles)
        colors.extend([color] * len(triangles))

    def band(a, b, color):
        # Rings advance clockwise as viewed from above.
        an, bn = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
        add(np.stack((a, b, bn), axis=1), color)
        add(np.stack((a, bn, an), axis=1), color)

    band(crest, upper, (136, 89, 72, 255))
    band(upper, outer_bottom, (176, 150, 124, 255))
    band(outer_bottom, back_bottom, (181, 170, 150, 255))
    band(court, crest, (176, 164, 144, 255))
    middle = xyz(center[None], central)[0]
    add(np.stack((np.broadcast_to(middle, court.shape), court, np.roll(court, -1, axis=0)), axis=1),
        (156, 151, 135, 255))
    return np.asarray(faces), np.asarray(colors, dtype=np.uint8), fit, wall


def mesh_payload(old, corners, normals, uv, colors=None, **changes):
    corners = (corners - ORIGIN) / SCALE - old["center"]
    attributes = [(corners, "<f4"), (normals, "<f4"), (uv, "<f4")]
    if colors is not None:
        attributes.append((colors, "u1"))
    blob, counts = pack_corners(attributes)
    return {**old, "counts": counts, "faces": len(corners), **changes}, blob


def vertical_heights(triangles, points):
    """Return the highest ray hit against the actual exported roof triangles."""
    a, b, c = triangles[:, :, (0, 2)].transpose(1, 0, 2)
    u, v = b - a, c - a
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    good = abs(determinant) > 1e-9
    d = points[:, None, :] - a[good]
    u, v = u[good], v[good]
    s = (d[..., 0] * v[:, 1] - d[..., 1] * v[:, 0]) / determinant[good]
    t = (u[:, 0] * d[..., 1] - u[:, 1] * d[..., 0]) / determinant[good]
    y = triangles[good, :, 1]
    hit = y[:, 0] + s * (y[:, 1] - y[:, 0]) + t * (y[:, 2] - y[:, 0])
    inside = (s >= -1e-5) & (t >= -1e-5) & (s + t <= 1 + 1e-5)
    return np.max(np.where(inside, hit, -np.inf), axis=1)


def old_cornice_edits(payload):
    values = [_value(payload["LocalFacadePlacements"])]
    if "FacadeBatches" in payload:
        values.extend(_value(item) for item in children_by_name(payload["FacadeBatches"]).values())
    edits, removed = [], []
    for value in values:
        data = json.loads(value.text)
        rows = data["modules"] if isinstance(data, dict) else data
        superseded = [row["id"] for row in rows if row.get("feature") == FEATURE
                      and row.get("kit") == "Cornice" and row["id"].startswith(f"cornice-{FEATURE}-")
                      and row["xyz"][1] > 66.5]
        if superseded:
            removed.extend(superseded)
            remaining = [row for row in rows if row["id"] not in superseded]
            if isinstance(data, dict):
                data["modules"] = remaining
            else:
                data = remaining
            edits.append((value, data))
    if not removed or len(set(removed)) != len(removed):
        raise ValueError("Calvin stock upper cornice placements are missing or duplicated")
    return edits, sorted(removed)


def replay_calvin(place, geometry_manifest, evidence_dir=None):
    """Patch a compatible native place and its conversion sidecar in place."""
    place = Path(place)
    if (geometry_manifest["meters_per_stud"] != SCALE
            or not np.array_equal(geometry_manifest["assembled_origin_east_up_south_m"], ORIGIN)):
        raise ValueError("Calvin requires the verified Berkeley assembly frame")
    sidecar = place.with_name("conversion.json")
    prior = sidecar.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())["ReplicatedStorage"]
    payload = children_by_name(children_by_name(storage)["WorldbloxPreview"])
    manifest = _value(payload["manifest"])
    meta = json.loads(manifest.text)
    if meta["metersPerStud"] != SCALE or json.loads(prior) != {"place": place.name, **meta}:
        raise ValueError("Calvin requires a synchronized native conversion sidecar")
    edits, removed = old_cornice_edits(payload)
    arrays = children_by_name(payload["Geometry"])
    matches = {row["node"]: (i, row) for i, row in enumerate(meta["meshes"])
               if row["node"] in HASHES and row["chunk"] == 1}
    cols = {}
    for name, (_, row) in matches.items():
        blob = _native_blob(arrays[row["key"]])
        if sha256(blob).hexdigest() != HASHES[name]:
            raise ValueError(f"Calvin stock geometry differs: {name}")
        cols[name] = geometry_columns(row, blob)
    if cols.keys() != HASHES.keys():
        raise ValueError("Calvin host roof or wall is missing")

    roof, wall = matches[ROOF][1], matches[WALL][1]
    center = np.asarray(roof["center"])[[0, 2]] * SCALE + ORIGIN[[0, 2]]
    primary, reference = [np.load(SURVEYS / f"{FEATURE}-{name}.npy")
                          for name in ("primary", "reference")]
    coeff, central, errors = survey_profile(center, primary, reference)
    faces, colors, fit, attachment = roof_geometry(roof, cols[ROOF], coeff, central)
    normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    if normal[:2 * len(attachment), 1].min() <= 0:
        # The native renderer respects vertex winding for the tile surface.
        faces = faces[:, (0, 2, 1)]
        normal = -normal
    if normal[:2 * len(attachment), 1].min() <= 0:
        raise ValueError("Calvin roof has inconsistent winding")
    new_roof = mesh_payload(roof, faces, np.repeat(normal[:, None], 3, axis=1),
                            np.zeros((*faces.shape[:2], 2)), np.repeat(colors[:, None], 3, axis=1),
                            maps={}, doubleSided=True)
    walls = source_positions(wall, cols[WALL])
    pre_cap = walls.copy()
    walls[..., 1] = np.minimum(walls[..., 1],
                               (fit(walls[..., (0, 2)].reshape(-1, 2)) - FASCIA + .035)
                               .reshape(walls.shape[:2]))
    changed = np.any(walls != pre_cap, axis=(1, 2))
    cross = np.cross(walls[:, 1] - walls[:, 0], walls[:, 2] - walls[:, 0])
    keep = ~changed | (np.linalg.norm(cross, axis=1) > 1e-7)
    new_wall = mesh_payload(wall, walls[keep], cols[WALL][1][keep], cols[WALL][2][keep])
    roof_positions = source_positions(new_roof[0], geometry_columns(*new_roof))
    contact = vertical_heights(roof_positions, attachment) - fit(attachment)
    if not np.isfinite(contact).all() or abs(contact).max() > .025:
        raise ValueError("Calvin eave does not register to the existing wall perimeter")
    for name, samples in (("primary", primary), ("reference", reference)):
        r = np.linalg.norm(samples[:, :2] - center, axis=1)
        use = (r < 9) | ((r >= 10.5) & (r < 17))
        sample = samples[use]
        heights = vertical_heights(roof_positions, sample[:, :2])
        residual = abs(heights - sample[:, 2])
        if not np.isfinite(residual).all() or np.quantile(residual, .9) > .55:
            raise ValueError(f"Packed Calvin roof failed the {name} vertical-ray test")
        errors[name].update(mesh_ray_count=len(sample), mesh_ray_p90_m=float(np.quantile(residual, .9)))
    wall_roundtrip = geometry_columns(*new_wall)
    for before, after in zip(cols[WALL], wall_roundtrip, strict=True):
        if not np.allclose(before[~changed], after[~changed[keep]], rtol=0, atol=2e-5):
            raise ValueError("Calvin replay changed untouched wall attributes")
    for info, blob in (new_roof, new_wall):
        _verify_mesh(info, blob, meta)
        payload["Geometry"].remove(arrays[info["key"]])
        put_bytes(payload["Geometry"], info["key"], blob)
        meta["meshes"][matches[info["node"]][0]] = info
    for value, data in edits:
        value.text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    meta["triangles"] = sum(row["faces"] for row in meta["meshes"])
    manifest.text = json.dumps(meta, separators=(",", ":"), allow_nan=False)
    place_hash = _publish(place, tree, meta, sidecar, prior)
    return {"feature": FEATURE, "tile": "r03_c08", "meters_per_stud": SCALE,
            "nodes": {ROOF: new_roof[0]["faces"], WALL: new_wall[0]["faces"]},
            "center_east_south_m": center.tolist(), "inner_radius_m": INNER_RADIUS,
            "inferred_overhang_m": OVERHANG, "inferred_fascia_depth_m": FASCIA,
            "lower_center_elevation_m": central, "eave_elevation_range_m":
            [float(np.min(fit(attachment))), float(np.max(fit(attachment)))],
            "attached_wall_stations": len(attachment), "max_roof_registration_error_m": float(abs(contact).max()),
            "removed_procedural_cornice_ids": removed,
            "survey_files": [f".cache/return-roofs-campus/{FEATURE}-{name}.npy"
                             for name in ("primary", "reference")],
            "wall_faces_affected": int(changed.sum()), "wall_faces_removed": int((~keep).sum()),
            "survey_comparison": errors, "place_sha256": place_hash,
            "source_photos": ["photo-reference/d0a09633fefbdc78.jpg",
                              "accessibility-photos/459f069e58a0f1d8d0.jpg",
                              "accessibility-photos/b3b53369bbbec19ad8.jpg"],
            "limitations": "Existing facade openings and all collision are retained. Roof materials and eave cross-section are approximations. No Studio validation."}


if __name__ == "__main__":
    import sys
    result = replay_calvin(sys.argv[1], json.loads(Path(sys.argv[2]).read_text()))
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + "\n")
