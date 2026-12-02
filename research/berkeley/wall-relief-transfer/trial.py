"""Berkeley W03 source-only wall-patch selection, measured surface construction, independent audit."""

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
W01 = HERE.parent / "wall-observability"
F37 = HERE.parents[1] / "transfer/facade-view-coverage"
sys.path[:0] = [str(W01), str(F37)]
import planes
import relief
from grade_relief import digest, physical

OUT = Path("build/wall-relief-transfer")
RAW = Path("build/wall-observability")
SIZE = np.array([6.0, 3.0])
STEPS = {"relief4": 0.04, "relief8": 0.08, "relief12": 0.12, "coarse50": 0.5}
METHODS = [*STEPS, "hierarchy"]
SOURCE = "primary_lidar"
REFERENCE = "evaluation_only_lidar"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )


def rows_for(label, keys, edges, source):
    path = RAW / (label + ".npz")
    if digest(path) != source["cropped_sha256"]:
        raise ValueError("Changed cropped airborne observations")
    ground = planes.LocalGround(Grid(), source["dataset"])
    with np.load(path) as raw:
        for key in keys:
            yield key, planes.samples(raw[key], edges[key], ground)[0], ground


def coordinates(samples, fit):
    """Distance along, absolute height, inward depth from the 2021 vertical fitted plane."""
    a, n, _, z = samples.T
    m = fit["slope"]
    q = np.hypot(1, m)
    da = a - fit["mid_m"]
    dn = n - fit["offset_m"]
    local = np.column_stack([(da + m * dn) / q, z, (m * da - dn) / q])
    return local[(local[:, 2] >= -0.2) & (local[:, 2] <= 0.6)]


def cropped(points, lower):
    uv = points[:, :2] - lower
    keep = ((uv >= 0) & (uv < SIZE)).all(axis=1)
    return np.column_stack([uv[keep], points[keep, 2]])


def occupied(points, step):
    return len(np.unique(np.floor(points[:, :2] / step).astype(int), axis=0))


def select_patch(points, fit, edge, ground):
    m = fit["slope"]
    q = np.hypot(1, m)
    lo, hi = (np.asarray(fit["along_support_m"]) - fit["mid_m"]) * q
    starts = np.unique(np.r_[np.arange(lo, hi - SIZE[0], 0.5), hi - SIZE[0]])
    direction = np.asarray(edge["axis"])
    outer = np.asarray(edge["outward"])
    start = np.asarray(edge["start"])
    winner = None
    for left in starts:
        center = left + SIZE[0] / 2
        along = fit["mid_m"] + center / q
        outside = (
            start + along * direction + np.array([0.75, 1.5, 2.25])[:, None] * outer
        )
        ground_z = ground(outside)
        if not np.isfinite(ground_z).any():
            continue
        base = np.nanmedian(ground_z)
        band = points[(points[:, 0] >= left) & (points[:, 0] < left + SIZE[0])]
        for relative_z in np.arange(1.5, 5.51, 0.5):
            lower = np.array([left, base + relative_z])
            selected = cropped(band, lower)
            rank = (
                occupied(selected, 0.5),
                len(selected),
                -abs(center - (hi + lo) / 2),
            )
            if winner is None or rank > winner[0]:
                winner = (rank, lower)
    if winner is None:
        return None
    rank, lower = winner
    center_xy = start + fit["mid_m"] * direction + fit["offset_m"] * outer
    u = (direction + m * outer) / q
    inward = (m * direction - outer) / q
    origin_xy = center_xy + lower[0] * u
    return {
        "key": edge["id"],
        "parent": edge["parent"],
        "lower": lower.tolist(),
        "origin": [origin_xy[0], -origin_xy[1], lower[1]],
        "basis": [[u[0], -u[1], 0], [0, 0, 1], [inward[0], -inward[1], 0]],
        "size": SIZE.tolist(),
        "fit": {k: fit[k] for k in ("slope", "offset_m", "mid_m")},
        "primary_returns": rank[1],
        "occupied_primary_50cm_cells": rank[0],
    }


def register():
    edges_file = RAW / "edges.json"
    fit_file = W01 / (SOURCE + "-planes.json")
    edges_doc, fit_doc = read(edges_file), read(fit_file)
    edges = {
        k: e for k, e in edges_doc["features"].items() if e["family"] == "ordinary"
    }
    reasons = Counter()
    eligible = []
    for key in sorted(edges):
        status = fit_doc["results"][key]["status"]
        if status == "measured":
            eligible.append(key)
        else:
            reasons[status] += 1
    src = edges_doc["flights"][SOURCE]
    if src != fit_doc["source"] or fit_doc["program_sha256"] != digest(
        W01 / "planes.py"
    ):
        raise ValueError("W01 primary source did not match fit provenance")
    patches = []
    for key, samples, ground in rows_for(SOURCE, eligible, edges, src):
        fit = fit_doc["results"][key]
        patch = select_patch(coordinates(samples, fit), fit, edges[key], ground)
        if patch is None:
            reasons["no_primary_ground_at_patch_centers"] += 1
        else:
            patches.append(patch)
    receipt = {
        "sources": {
            "primary": src,
            "primary_planes_sha256": digest(fit_file),
            "edges_sha256": digest(edges_file),
            "protocol_sha256": digest(HERE / "protocol.md"),
        },
        "ordinary_eligible_runs": len(edges),
        "ordinary_eligible_parents": len({r["parent"] for r in edges.values()}),
        "primary_measured_planes": len(eligible),
        "registration_abstentions": reasons,
        "patches": patches,
    }
    path = HERE / "registration.json"
    write(path, receipt)
    print(
        "Registered",
        len(patches),
        "/",
        len(edges),
        "primary only",
        digest(path),
        flush=True,
    )


def cell_sites(depths, step):
    iy, ix = np.nonzero(np.isfinite(depths))
    return np.column_stack([ix + 0.5, iy + 0.5]) * step, depths[iy, ix]


def emit(scenes, p, key, depths, step):
    v, f = relief.triangulate(depths, step)
    p["methods"][key] = relief.insert(scenes[key], p["key"], v, f, p)
    p["methods"][key]["robust_or_interpolated_cells"] = int(np.isfinite(depths).sum())


def load_assets(assets, names):
    result = {}
    for name in names:
        spec = assets[name]
        if spec is None:
            result[name] = None
            continue
        path = OUT / spec["file"]
        if digest(path) != spec["sha256"]:
            raise ValueError(f"Changed {name} physical mesh")
        result[name] = trimesh.load(path, force="scene", process=False)
    return result


def registered_edges(reg):
    path = RAW / "edges.json"
    if digest(path) != reg["sources"]["edges_sha256"]:
        raise ValueError("Changed registered wall frame inputs")
    return read(path)


def build():
    reg = read(HERE / "registration.json")
    edges = registered_edges(reg)["features"]
    patches = {p["key"]: p for p in reg["patches"]}
    scenes = {k: trimesh.Scene() for k in METHODS}
    assets = {}

    def save(name):
        if not scenes[name].geometry:
            assets[name] = None
            return
        path = OUT / (name + ".glb")
        path.write_bytes(scenes[name].export(file_type="glb"))
        assets[name] = {"file": path.name, "sha256": digest(path)}

    OUT.mkdir(parents=True, exist_ok=True)
    grids = {}
    for key, samples, _ in rows_for(SOURCE, patches, edges, reg["sources"]["primary"]):
        p = patches[key]
        points = cropped(coordinates(samples, p["fit"]), p["lower"])
        if len(points) != p["primary_returns"]:
            raise ValueError("Registered patch differs from construction")
        p["methods"] = {}
        for name, step in STEPS.items():
            depths = relief.grid(points, SIZE, step)
            emit(scenes, p, name, depths, step)
            p["methods"][name]["occupied_cells"] = occupied(points, step)
            if name == "relief4":
                grids[key] = depths
    for name in STEPS:
        save(name)
    coarse = load_assets(assets, ["relief8", "relief12"])
    for key, p in patches.items():
        fine = grids[key]
        for method in coarse:
            if not p["methods"][method]["triangles"]:
                continue
            sites, _ = cell_sites(np.zeros_like(fine), 0.04)
            depths, _ = physical(
                p, method, coarse[method], sites, relief.SOURCE_TO_GLTF
            )
            missing = ~np.isfinite(fine)
            fine[missing] = depths.reshape(fine.shape)[missing]
        emit(scenes, p, "hierarchy", fine, 0.04)
    save("hierarchy")
    out = {
        "assets": assets,
        "patches": list(patches.values()),
        "registration_sha256": digest(HERE / "registration.json"),
        "relief_py_sha256": digest(F37 / "relief.py"),
        "hierarchy_reference_sha256": digest(F37 / "fill.py"),
    }
    write(OUT / "manifest.json", out)
    print(
        "Built sealed construction", digest(OUT / "manifest.json"), assets, flush=True
    )


def physical_areas(p, method, scene):
    spec = p["methods"][method]
    if not spec["node"]:
        if spec["triangles"]:
            raise ValueError("Missing physical geometry")
        return 0.0
    transform, name = scene.graph[spec["node"]]
    mesh = scene.geometry[name]
    if len(mesh.faces) != spec["triangles"]:
        raise ValueError("Physical face count differs from manifest")
    vertices = (
        trimesh.transform_points(mesh.vertices, transform) @ relief.SOURCE_TO_GLTF
    )
    uv = ((vertices - p["origin"]) @ np.asarray(p["basis"])[:2].T)[mesh.faces]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    return float(0.5 * abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())


def site_metrics(pred, truth):
    keep = np.isfinite(pred)
    actual = abs(truth[keep] - pred[keep])
    flat = abs(truth[keep])
    return {
        "reference_sites": len(truth),
        "physical_hits": int(keep.sum()),
        "sum_abs_error_m": float(actual.sum()),
        "sum_flat_abs_error_same_hits_m": float(flat.sum()),
        "within_5cm": int((actual <= 0.05).sum()),
        "flat_within_5cm_same_hits": int((flat <= 0.05).sum()),
        "gain_ge_5cm": int((flat - actual >= 0.05).sum()),
        "harm_ge_5cm": int((actual - flat >= 0.05).sum()),
    }


def summarize(rows):
    def total(items):
        c = Counter()
        for item in items:
            c.update(item)
        return dict(c)

    result = {
        "registered_patches": len(rows),
        "distinct_parents": len({p["parent"] for p in rows}),
        "registered_area_m2": len(rows) * float(np.prod(SIZE)),
        "primary_returns": sum(p["primary_returns"] for p in rows),
        "independent_returns": sum(p["reference_raw_returns"] for p in rows),
        "methods": {},
    }
    for method in METHODS:
        cases = [p["methods"][method] for p in rows]
        result["methods"][method] = {
            "patches_emitting": sum(c["triangles"] > 0 for c in cases),
            "patches_abstaining": sum(c["triangles"] == 0 for c in cases),
            "patches_with_any_robust_or_interpolated_cell": sum(
                c["robust_or_interpolated_cells"] > 0 for c in cases
            ),
            **total(
                [
                    {
                        k: c[k]
                        for k in (
                            "triangles",
                            "projected_area_m2",
                            "robust_or_interpolated_cells",
                            "occupied_cells",
                        )
                        if k in c
                    }
                    for c in cases
                ]
            ),
            "grade": {
                mode: total([c["grade"][mode] for c in cases])
                for mode in ("robust4", "robust50", "raw")
            },
        }
    return result


def grade():
    manifest_path = OUT / "manifest.json"
    manifest = read(manifest_path)
    if manifest["registration_sha256"] != digest(HERE / "registration.json"):
        raise ValueError("Changed source registration")
    reg = read(HERE / "registration.json")
    # Previous independent W01 labels stratify only this evaluation, after geometry is sealed.
    w01 = read(W01 / "cross-flight.json")
    established = {
        r["id"]
        for r in w01
        if r["family"] == "ordinary" and r["status"] == "dual_confirmed"
    }
    edges_doc = registered_edges(reg)
    ref = edges_doc["flights"][REFERENCE]
    patches = {p["key"]: p for p in manifest["patches"]}
    if not established <= patches.keys():
        raise ValueError("A W01 confirmed edge is absent from the registered sample")
    loaded = load_assets(manifest["assets"], METHODS)
    rows = []
    for key, samples, _ in rows_for(REFERENCE, patches, edges_doc["features"], ref):
        p = patches[key]
        points = cropped(coordinates(samples, p["fit"]), p["lower"])
        sites = {"raw": (points[:, :2], points[:, 2])}
        for tag, step in (("robust4", 0.04), ("robust50", 0.5)):
            sites[tag] = cell_sites(relief.grid(points, SIZE, step), step)
        p["reference_raw_returns"] = len(points)
        for name in METHODS:
            result = p["methods"][name]
            result["projected_area_m2"] = physical_areas(p, name, loaded[name])
            result["grade"] = {}
            for kind, (uv, truth) in sites.items():
                pred, _ = physical(p, name, loaded[name], uv, relief.SOURCE_TO_GLTF)
                result["grade"][kind] = site_metrics(pred, truth)
        rows.append(p)
    audited_path = OUT / "per-patch.json"
    write(audited_path, rows)
    # Keep the complete per-patch audit portable without duplicating its 1.7 MB text.
    (HERE / "per-patch.json.gz").write_bytes(
        gzip.compress(audited_path.read_bytes(), mtime=0)
    )
    summary = {
        "registration_sha256": manifest["registration_sha256"],
        "manifest_sha256": digest(manifest_path),
        "per_patch_sha256": digest(audited_path),
        "program_sha256": digest(Path(__file__)),
        "primary_source": reg["sources"]["primary"],
        "independent_source": ref,
        "assets": manifest["assets"],
        "ordinary_eligible_runs": reg["ordinary_eligible_runs"],
        "ordinary_eligible_parents": reg["ordinary_eligible_parents"],
        "registration_abstentions": reg["registration_abstentions"],
        "all_registered": summarize(rows),
        "w01_independently_confirmed_evaluation_stratum": summarize(
            [p for p in rows if p["key"] in established]
        ),
    }
    write(HERE / "results.json", summary)
    print(
        json.dumps(
            {
                k: {
                    m: (
                        v["patches_emitting"],
                        v["triangles"],
                        v["projected_area_m2"],
                        v["grade"]["raw"]["physical_hits"],
                    )
                    for m, v in summary[k]["methods"].items()
                }
                for k in (
                    "all_registered",
                    "w01_independently_confirmed_evaluation_stratum",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("register", "build", "grade"))
    {"register": register, "build": build, "grade": grade}[cli.parse_args().phase]()
