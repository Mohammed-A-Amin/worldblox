"""Fit directional crown envelopes from one point flight and grade a second capture."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import trimesh
from returns import HERE, digest, load_crowns

from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.terrain_fit import raster_centers

METHODS = ("existing", "isotropic", "directional", "fixed_width")
LEVELS = np.array([0.25, 0.50, 0.75])
SECTORS = 8
STEP = 2 * np.pi / SECTORS


def radii_at(mesh, center, t, angles):
    """First horizontal ray exit from the actual triangles at a given normalized height."""
    xyz = mesh.triangles
    e1 = xyz[:, 1] - xyz[:, 0]
    e2 = xyz[:, 2] - xyz[:, 0]
    y0, y1 = mesh.bounds[:, 1]
    start = np.array([center[0], y0 + t * (y1 - y0), center[1]])
    s = start - xyz[:, 0]
    q = np.cross(s, e1)
    result = []
    for a in angles:
        direction = np.array([np.cos(a), 0, np.sin(a)])
        h = np.cross(direction, e2)
        det = np.einsum("ij,ij->i", e1, h)
        use = abs(det) > 1e-8
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=use)
        u = np.einsum("ij,ij->i", s, h) * inv
        v = q @ direction * inv
        distances = np.einsum("ij,ij->i", q, e2) * inv
        good = (
            use
            & (u > -0.000001)
            & (v > -0.000001)
            & (u + v < 1.000001)
            & (distances > 0)
        )
        result.append(distances[good].min() if good.any() else np.nan)
    return np.array(result)


def profiles(points, center, height, rotation=0.0, registration=0.0):
    volumes = np.full((len(LEVELS), SECTORS), np.nan)
    support = np.zeros_like(volumes, dtype=int)
    if not len(points):
        return volumes, support
    xy = points[:, [0, 2]].astype(float) - center
    r = np.linalg.norm(xy, axis=1)
    frac = (points[:, 1] - registration - height[0]) / (height[1] - height[0])
    sectors = (
        np.floor((np.arctan2(xy[:, 1], xy[:, 0]) - rotation + STEP / 2) / STEP).astype(
            int
        )
        % SECTORS
    )
    for b, layer in enumerate(LEVELS):
        level = abs(frac - layer) <= 0.10
        for sector in range(SECTORS):
            subset = level & (sectors == sector)
            if subset.sum() < 5:
                continue
            cells = np.floor((xy[subset] + center) / 0.35).astype(int)
            _, ids = np.unique(cells, axis=0, return_inverse=True)
            n = ids.max() + 1
            if n < 3:
                continue
            rr = np.full(n, -np.inf)
            np.maximum.at(rr, ids, r[subset])
            volumes[b, sector] = np.quantile(rr, 0.90)
            support[b, sector] = n
    return volumes, support


def deform(mesh, center, radius, observed, mode):
    m = mesh.copy()
    original = np.array(
        [radii_at(mesh, center, t, np.arange(SECTORS) * STEP) for t in LEVELS]
    )
    mask = np.isfinite(observed) & np.isfinite(original)
    scale = np.ones_like(original)
    for b in range(len(LEVELS)):
        eligible = mask[b]
        if mode == "isotropic":
            if eligible.sum() < 3:
                continue
            scale[b] = np.median(observed[b, eligible] / original[b, eligible])
        else:
            np.divide(observed[b], original[b], out=scale[b], where=eligible)
    scale = (1 + np.clip(scale, 0.75, 1.20)) / 2
    if mode == "fixed_width":
        scale.fill(1.10)
    v = m.vertices.copy()
    xy = v[:, [0, 2]] - center
    directions = np.arctan2(xy[:, 1], xy[:, 0]) / STEP
    indices = np.floor(directions).astype(int)
    weight = directions - indices
    y0, y1 = m.bounds[:, 1]
    for i, vec in enumerate(xy):
        left = scale[:, indices[i] % SECTORS]
        right = scale[:, (indices[i] + 1) % SECTORS]
        gain = np.interp(
            (v[i, 1] - y0) / (y1 - y0),
            [0, *LEVELS, 1],
            [1, *((1 - weight[i]) * left + weight[i] * right), 1],
        )
        r = np.linalg.norm(vec)
        if r > 0.0001:
            v[i, [0, 2]] = center + vec * min(gain, radius / r)
    m.vertices = v
    if not m.is_volume or not m.is_winding_consistent:
        raise ValueError("Non-solid crown")
    return m


def points_for(folder, source, label, count):
    path = folder / (label + ".npy")
    if digest(path) != source["flights"][label]["extracted_sha256"]:
        raise ValueError("Changed raw crown extraction")
    points = np.load(path)
    ids = points[:, 0].astype(int)
    order = np.argsort(ids, kind="stable")
    return np.split(
        points[order, 1:], np.cumsum(np.bincount(ids, minlength=count))[:-1]
    )


def registration(survey, center, radius):
    r = radius + 12
    xy = raster_centers([*(center - r), *(center + r)], 2, (1.0, 1.0))
    d = np.linalg.norm(xy - center, axis=1)
    xy = xy[(d >= radius + 0.75) & (d <= r)]
    offsets = survey.reference_ground(*xy.T) - survey.observed_ground(*xy.T)
    offsets = offsets[np.isfinite(offsets)]
    if len(offsets) < 8:
        return None, len(offsets)
    shift = np.median(offsets)
    if abs(shift) > 0.75 or np.median(abs(offsets - shift)) > 0.30:
        return None, len(offsets)
    return float(shift), len(offsets)


def summarize(rows):
    good = [r for r in rows if "errors" in r]
    out = {
        "total": len(rows),
        "fitted_with_any_directional_support": sum(
            r["construction_supported_sectors"] > 0 for r in rows
        ),
        "scored_crowns": len(good),
        "supported_comparison_sectors": sum(
            r["reference_supported_sectors"] for r in good
        ),
        "metrics": {},
    }
    if not good:
        return out
    b = np.array([r["errors"]["existing"]["mae"] for r in good])
    for m in METHODS:
        e = np.array([r["errors"][m]["mae"] for r in good])
        out["metrics"][m] = {
            "equal_crown_mean_absolute_radius_error_m": float(e.mean()),
            "across_crown_p90_mae_m": float(np.quantile(e, 0.9)),
            "equal_crown_mean_signed_radius_error_m": float(
                np.mean([r["errors"][m]["signed_mean"] for r in good])
            ),
            "equal_crown_fraction_measured_boundary_inside": float(
                np.mean([r["errors"][m]["fraction_inside"] for r in good])
            ),
            "improved_crowns_over_5cm": int(np.sum(e + 0.05 < b)),
            "worsened_crowns_over_5cm": int(np.sum(e > b + 0.05)),
            "triangles": sum(r["triangles"] for r in rows),
        }
        directional = [
            r["errors"][m]["size_centered_azimuth_mae"]
            for r in good
            if r["errors"][m]["size_centered_azimuth_mae"] is not None
        ]
        out["metrics"][m]["size_centered_azimuth"] = {
            "crowns": len(directional),
            "equal_crown_error_m": float(np.mean(directional)) if directional else None,
        }
        z = [r["height"][m] for r in good if r["height"][m].get("paired", 0) >= 4]
        out["metrics"][m]["secondary_upper_surface"] = {
            "crowns": len(z),
            "mean_equal_crown_absolute_height_error_m": float(
                np.mean([v["mae"] for v in z])
            )
            if z
            else None,
            "older_return_hits": sum(r["height"][m]["hits"] for r in good),
            "older_return_sites": sum(r["height"][m]["eligible"] for r in good),
        }
    return out


def run(region, folder, cache):
    base, _, scene, ids, centers, radii = load_crowns(region)
    source = json.loads((folder / "sources.json").read_bytes())
    if ids != source["ids"]:
        raise ValueError("Proposal centers differ from extraction")
    current = points_for(folder, source, "primary_lidar", len(ids))
    metadata = {r["id"]: r for r in base["records"]}
    rows = []
    scenes = {m: scene.copy() for m in METHODS}
    for i, k in enumerate(ids):
        old = scene.geometry[k]
        obs, support = profiles(current[i], centers[i], old.bounds[:, 1])
        row = {
            "id": k,
            "zone": metadata[k]["zone"],
            "construction_supported_sectors": int((support > 0).sum()),
            "construction_points_in_neighborhood": len(current[i]),
            "triangles": len(old.faces),
        }
        rows.append(row)
        for name in METHODS[1:]:
            new = deform(old, centers[i], radii[i], obs, name)
            scenes[name].geometry[k].vertices = new.vertices
    assets = {}
    for m, s in scenes.items():
        out = folder / (m + ".glb")
        s.export(out)
        scenes[m] = trimesh.load(out, force="scene", process=False)
        assets[m] = digest(out)
    # The shape proposal has been sealed. Reference points and surveyed ground registration only enter below.
    reference = points_for(folder, source, "evaluation_only_lidar", len(ids))
    prepare = run_path(str(HERE.parent / "crown-fitting/evaluate.py"))["prepare"]
    _, survey = prepare(region, cache)
    for i, row in enumerate(rows):
        k = row["id"]
        center = centers[i]
        radius = radii[i]
        base_mesh = scenes["existing"].geometry[k]
        variants = {m: scenes[m].geometry[k] for m in METHODS}
        for name, v in variants.items():
            trunk = scenes[name].geometry[k + "_trunk"]
            old_trunk = scenes["existing"].geometry[k + "_trunk"]
            if not (
                np.array_equal(trunk.vertices, old_trunk.vertices)
                and np.array_equal(trunk.faces, old_trunk.faces)
                and np.array_equal(v.vertices[:, 1], base_mesh.vertices[:, 1])
                and np.array_equal(v.faces, base_mesh.faces)
                and v.is_volume
                and np.max(np.linalg.norm(v.vertices[:, [0, 2]] - center, axis=1))
                <= radius + 0.0002
            ):
                raise ValueError(
                    "Crown center, allowed envelope, upper height, topology or trunk changed"
                )
        offset, n = registration(survey, center, radius)
        row.update(
            registration_ground_pairs=n,
            reference_ground_offset_m=offset,
            reference_neighborhood_points=len(reference[i]),
        )
        if offset is None:
            row["status"] = "unregistered"
            continue
        observed, support = profiles(
            reference[i], center, base_mesh.bounds[:, 1], STEP / 2, offset
        )
        valid = support > 0
        row["reference_supported_sectors"] = int(valid.sum())
        if valid.sum() < 4:
            row["status"] = "insufficient_independent_sector_support"
            continue
        angles = (np.arange(SECTORS) + 0.5) * STEP
        row.update(status="scored", errors={}, height={})
        xy = raster_centers([*(center - radius), *(center + radius)], 1, (0.5, 0.5))
        yref = survey.reference_surface(*xy.T) - offset
        ground = survey.ground(*xy.T)
        high = np.isfinite(yref) & (yref > ground + 2)
        caps = {m: mesh_heights(v, xy) for m, v in variants.items()}
        common = high.copy()
        for v in caps.values():
            common &= np.isfinite(v)
        for m, v in variants.items():
            prediction = np.array(
                [radii_at(v, center, layer, angles) for layer in LEVELS]
            )
            if not np.isfinite(prediction[valid]).all():
                raise ValueError("A horizontal ray missed a scored crown")
            e = prediction[valid] - observed[valid]
            residual = prediction - observed
            shapes = []
            for b, mask in enumerate(valid):
                if mask.sum() >= 3:
                    local = residual[b, mask]
                    shapes.extend(abs(local - local.mean()))
            row["errors"][m] = {
                "mae": float(np.mean(abs(e))),
                "signed_mean": float(e.mean()),
                "size_centered_azimuth_mae": float(np.mean(shapes)) if shapes else None,
                "fraction_inside": float(np.mean(e >= 0)),
                "mae_by_layer": [
                    float(np.mean(abs(prediction[b, valid[b]] - observed[b, valid[b]])))
                    if valid[b].any()
                    else None
                    for b in range(3)
                ],
            }
            row["height"][m] = {
                "eligible": int(high.sum()),
                "hits": int((high & np.isfinite(caps[m])).sum()),
                "paired": int(common.sum()),
                "mae": float(np.mean(abs(caps[m][common] - yref[common])))
                if common.any()
                else None,
            }
    return {
        "protocol_sha256": digest(HERE / "protocol.md"),
        "placebo_protocol_sha256": digest(HERE / "control-protocol.md"),
        "existing_E11_sha256": source["baseline_sha256"],
        "sources": source["flights"],
        "raw_selection": "LAS vegetation classes 3-5, or class 1 from pulses with multiple returns; all local kept samples were class 1.",
        "geometries": assets,
        "groups": {
            k: summarize(r)
            for k, r in [
                ("all", rows),
                *(
                    (z, [r for r in rows if r["zone"] == z])
                    for z in sorted({r["zone"] for r in rows})
                ),
            ]
        },
        "records": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("region", choices=("berkeley", "oakland"))
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    result = run(a.region, a.folder, a.cache)
    write_json(a.report, result)
    print(json.dumps(result["groups"]["all"], indent=2))
