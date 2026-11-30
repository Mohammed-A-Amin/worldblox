"""Read-only scoring of roof policy candidates on serialized and reloaded GLBs."""

from dataclasses import asdict, dataclass
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon

from .buildings import (
    Building,
    DEFAULT_POLICY,
    LOCAL_PLANE_POLICY,
    RoofPolicy,
    _lattice,
    prepare_building,
    roof_heights,
    shell,
)


@dataclass
class Case:
    feature_id: str
    building: Building
    train_mask: np.ndarray
    targets_xy: np.ndarray
    targets_z: np.ndarray
    reference: str
    ground_offset_m: float | None


def _spatial_mask(xy):
    # The split depends only on the absolute position in the region, never height or policy.
    bx, bz = np.floor(xy.T / 5).astype(np.int64)
    return ((bx * 73856093) ^ (bz * 19349663)) % 4 != 0


def _sample_cases(features, limit):
    ordered = sorted(features, key=lambda f: (f[1].area, f[0]))
    # Cover the size range while avoiding a prefix bias from an OSM export's object ordering.
    if len(ordered) <= limit:
        return ordered
    return [
        group[len(group) // 2]
        for group in (
            [ordered[i] for i in chunk]
            for chunk in np.array_split(np.arange(len(ordered)), limit)
        )
    ]


def _independent_reference(poly, building, survey):
    if not hasattr(survey, "reference_surface") or not hasattr(
        survey, "reference_ground"
    ):
        return None
    ring = poly.buffer(10).difference(poly.buffer(1))
    checks = _lattice(ring, 3)
    if len(checks) < 10:
        return None
    differences = survey.reference_ground(*checks.T) - survey.ground(*checks.T)
    stable = differences[np.isfinite(differences)]
    if len(stable) < 10 or np.median(np.abs(stable - np.median(stable))) > 0.5:
        return None
    offset = float(np.median(stable))
    if abs(offset) > 1.0:
        return None
    xy = _lattice(poly, max(2.5, (poly.area / 1200) ** 0.5))
    if not len(xy):
        return None
    h = survey.reference_surface(*xy.T) - offset
    good = np.isfinite(h) & (h > building.wall_ground + 1.4)
    if good.sum() < 20:
        return None
    return xy[good], h[good], offset


def prepare_cases(features, survey):
    """Freeze separated, full-building development and eastern evaluation blocks.

    features is an iterable of (stable feature ID, Polygon in local meters, OSM tags).
    Development references are spatially held back before constructing each mesh.
    Final cases prefer a separate acquisition and retain a labeled same-flight fallback.
    """
    raw = [
        (str(k), p, t)
        for k, p, t in features
        if isinstance(p, Polygon)
        and p.is_valid
        and p.area >= 65
        and t.get("building") not in ("roof", "carport")
        and t.get("building:part") != "roof"
    ]
    if len(raw) < 2:
        raise ValueError(
            "Need at least two disjoint building footprints for development and final tests"
        )
    x = np.array([p.centroid.x for _, p, _ in raw])
    split = float(np.floor(np.quantile(x, 0.67) / 143.36) * 143.36)
    if split <= min(x):
        split = float(np.median(x))
    dev_src = [entry for entry in raw if entry[1].bounds[2] <= split]
    final_src = [entry for entry in raw if entry[1].bounds[0] > split]
    groups = []
    for is_final, pool, num in [(False, dev_src, 18), (True, final_src, 12)]:
        cases = []
        for feature_id, poly, tags in _sample_cases(pool, num):
            building = prepare_building(poly, tags, survey)
            samples = building.samples
            mask = _spatial_mask(samples.xy)
            if mask.sum() < 18 or (~mask).sum() < 10:
                continue
            xy, h = samples.xy[~mask], samples.surface[~mask]
            source, offset = "same-flight withheld 5m patches", None
            if is_final:
                reference = _independent_reference(poly, building, survey)
                if reference is not None:
                    xy, h, offset = reference
                    mask = np.ones(len(samples.xy), dtype=bool)
                    source = "independent earlier airborne survey"
            cases.append(Case(feature_id, building, mask, xy, h, source, offset))
        groups.append(cases)
    if not all(groups):
        raise ValueError(
            "Insufficient measured roofs in disjoint development and evaluation blocks"
        )
    return tuple(groups)


def mesh_heights(mesh, xy):
    """Vertical intersections with the actual upward-facing triangles at each reference XY."""
    triangles = mesh.vertices[mesh.faces]
    flat = triangles[:, :, [0, 2]]
    d1, d2 = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    den = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    roof = den < -1e-9
    tri, flat, d1, d2, den = triangles[roof], flat[roof], d1[roof], d2[roof], den[roof]
    out = np.full(len(xy), -np.inf)
    if len(tri):
        tree = shapely.STRtree(shapely.polygons(flat))
        pi, ti = tree.query(shapely.points(xy))
        delta = xy[pi] - flat[ti, 0]
        u = (delta[:, 0] * d2[ti, 1] - delta[:, 1] * d2[ti, 0]) / den[ti]
        v = (d1[ti, 0] * delta[:, 1] - d1[ti, 1] * delta[:, 0]) / den[ti]
        hit = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
        ht = (
            tri[ti, 0, 1]
            + u * (tri[ti, 1, 1] - tri[ti, 0, 1])
            + v * (tri[ti, 2, 1] - tri[ti, 0, 1])
        )
        np.maximum.at(out, pi[hit], ht[hit])
    out[~np.isfinite(out)] = np.nan
    return out


def evaluate_policy(cases, policy, *, detail=False):
    if not len(cases):
        raise ValueError("Cannot score an empty set of buildings")
    records = []
    residuals = []
    total_scored = total_expected = total_triangles = 0
    for case in cases:
        top, method, _ = roof_heights(case.building, policy, case.train_mask)
        candidate = shell(case.building, top)
        if not candidate.is_volume:
            raise ValueError(f"Invalid exterior shell for {case.feature_id}")
        # Model I/O is intentionally inside the grader: this measures delivered GLB precision.
        restored = trimesh.load(
            BytesIO(candidate.export(file_type="glb")),
            file_type="glb",
            force="mesh",
            process=False,
        )
        predicted = mesh_heights(restored, case.targets_xy)
        good = np.isfinite(predicted)
        err = np.abs(predicted[good] - case.targets_z[good])
        total_expected += len(predicted)
        total_scored += len(err)
        total_triangles += len(restored.faces)
        residuals.extend(err.tolist())
        records.append(
            {
                "feature_id": case.feature_id,
                "reference": case.reference,
                "roof_method": method,
                "samples": len(predicted),
                "coverage": float(good.mean()),
                "median_abs_m": float(np.median(err)) if len(err) else None,
                "p90_abs_m": float(np.quantile(err, 0.9)) if len(err) else None,
                "registration_ground_offset_m": case.ground_offset_m,
            }
        )
    if not residuals or total_expected == 0:
        raise ValueError("No exported roof intersects the evaluation positions")
    # Give each building equal voting weight. Missing coverage is penalized independently.
    losses = [
        (r["median_abs_m"] + 0.35 * r["p90_abs_m"])
        if r["samples"] and r["median_abs_m"] is not None
        else 100
        for r in records
    ]
    coverage = total_scored / total_expected
    metrics = {
        "combined_score": float(coverage / (1 + np.mean(losses))),
        "median_abs_m": float(np.median(residuals)),
        "p90_abs_m": float(np.quantile(residuals, 0.9)),
        "coverage": float(coverage),
        "buildings": len(cases),
        "samples": total_scored,
        "triangles": int(total_triangles),
    }
    if detail:
        metrics["per_building"] = records
    return metrics


def select_policy(features, survey, report_path):
    """A reproducible numerical comparison that works without an LLM service."""
    dev, locked = prepare_cases(features, survey)
    rng = np.random.default_rng(180)
    random_policy = RoofPolicy(
        "seeded-random",
        int(rng.integers(2, 25)),
        float(rng.uniform(0.3, 4)),
        float(rng.uniform(0, 1)),
        float(rng.uniform(0.1, 1)),
        float(rng.uniform(0.5, 15)),
    )
    candidates = (DEFAULT_POLICY, LOCAL_PLANE_POLICY, random_policy)
    results = {p.name: evaluate_policy(dev, p, detail=True) for p in candidates}
    selected = max(candidates, key=lambda p: results[p.name]["combined_score"])
    report = {
        "policies": [asdict(p) for p in candidates],
        "development": results,
        "selected": asdict(selected),
        "final_selected": evaluate_policy(locked, selected, detail=True),
        "final_handwritten": evaluate_policy(locked, DEFAULT_POLICY, detail=True),
        "protocol": "Selection uses current flight with 5 m patch holdouts in western blocks. "
        "Final eastern buildings are disjoint and use the earlier scan where available. "
        "Historic discrepancies may reflect construction or vegetation; foliage-filtered "
        "surface returns are proxies, not hand-labeled roof ground truth.",
    }
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return selected
