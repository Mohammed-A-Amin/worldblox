"""Fit roof vertices to measured heights and locally corroborated optional roof planes."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import shapely
import trimesh
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree

from .buildings import _lattice
from .experiment import mesh_heights


def projection(mesh, xy):
    """Map exposed vertical-ray intersections to barycentric weights on welded vertices."""
    tri = mesh.vertices[mesh.faces][:, :, [0, 2]]
    uv = tri[:, 1:] - tri[:, :1]
    det = uv[:, 0, 0] * uv[:, 1, 1] - uv[:, 0, 1] * uv[:, 1, 0]
    upward = np.flatnonzero(det < -1e-9)
    tree = shapely.STRtree(shapely.polygons(tri[upward]))
    point, ix = tree.query(shapely.points(xy))
    face = upward[ix]
    delta = xy[point] - tri[face, 0]
    u = (delta[:, 0] * uv[face, 1, 1] - delta[:, 1] * uv[face, 1, 0]) / det[face]
    v = (uv[face, 0, 0] * delta[:, 1] - uv[face, 0, 1] * delta[:, 0]) / det[face]
    weights = np.column_stack((1 - u - v, u, v))
    inside = (weights >= -1e-8).all(axis=1)
    weights, face, point = weights[inside], face[inside], point[inside]
    vertices = mesh.faces[face]
    height = (mesh.vertices[vertices, 1] * weights).sum(axis=1)
    # Highest triangle wins overlaps. Original face index breaks equal-height ties.
    order = np.lexsort((face, -height, point))
    keep = order[np.unique(point[order], return_index=True)[1]]
    cols = vertices[keep].ravel()
    A = sparse.csr_matrix(
        (weights[keep].ravel(), (np.repeat(np.arange(len(keep)), 3), cols)),
        shape=(len(keep), len(mesh.vertices)),
    )
    return point[keep], A


def fit_mesh(mesh, xy, primary):
    # OpenGL material/UV boundaries can duplicate vertices without separating the shell.
    # Weld exactly coincident positions for the fit, then move every copy together.
    verts, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    welded = trimesh.Trimesh(verts, inverse[mesh.faces], process=False)
    hits, A = projection(welded, xy)
    residual = primary[hits] - A @ verts[:, 1]
    delta = np.zeros(len(verts))
    enough = len(residual) >= 20
    if enough:
        for _ in range(3):
            error = residual - A @ delta
            scale = np.sqrt(np.minimum(1, 0.5 / np.maximum(np.abs(error), 1e-9)))
            # lsqr damp squares the coefficient in the L2 penalty toward the original mesh.
            scaled = A.multiply(scale[:, None]).tocsr()
            delta = lsqr(
                scaled, residual * scale, damp=1.0, atol=1e-5, btol=1e-5, iter_lim=80
            )[0].clip(-1.5, 1.5)
    candidate = mesh.copy()
    candidate.vertices[:, 1] += delta[inverse]
    return candidate, {
        "primary_sites": len(hits),
        "primary_p90_m": float(np.quantile(abs(residual), 0.9)) if enough else None,
        "changed_vertices_fraction": float((abs(delta) > 0.01).mean()),
        "max_shift_m": float(abs(delta).max()),
    }


class RoofGuides:
    """Checked native solids in the assembled GLB frame, read only as fitting evidence."""

    def __init__(self, directory, map_source, survey, origin):
        self.directory = Path(directory)
        raw = (self.directory / "run.json").read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        info = json.loads(raw)
        construction = {
            "map": map_source.get("responses_sha256"),
            "survey": survey.provenance.get("primary_lidar", {}).get(
                "snapshot_manifest_sha256"
            ),
        }
        image = survey.provenance.get("naip", {})
        if (
            not all(construction.values())
            or info["construction_snapshot"] != construction
            or not isinstance(image, dict)
            or not image.get("sha256")
            or info["imagery_sha256"] != image["sha256"]
            or not np.allclose(info["origin"], origin, rtol=0, atol=1e-6)
        ):
            raise ValueError(
                "Native roof candidates must use this grid, primary survey and imagery"
            )
        self.features = info["features"]
        self.origin = np.asarray(origin)

    def get(self, ident):
        row = self.features.get(ident)
        if row is None or row["status"] != "exported":
            return None
        filename = self.directory / "models" / (ident + ".glb")
        raw = filename.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Native roof file changed for {ident}")
        mesh = trimesh.load(BytesIO(raw), file_type="glb", force="mesh", process=False)
        mesh.apply_translation(self.origin)
        return mesh


def native_targets(xy, observed, native):
    target = observed.copy()
    if native is None or len(observed) < 20:
        return target, 0
    z = mesh_heights(native, xy)
    distance, near = cKDTree(xy).query(xy, k=8)
    diff = abs(observed[near] - z[near])
    supported = (
        (distance[:, -1] <= 5)
        & np.isfinite(diff).all(axis=1)
        & (np.median(diff, axis=1) <= 0.35)
        & (np.quantile(diff, 0.8, axis=1) <= 1)
    )
    target[supported] = z[supported]
    return target, int(supported.sum())


def fit_observed_roof(mesh, poly, survey, native=None):
    xy = _lattice(poly, max(1, np.sqrt(poly.area / 8000)))
    surface = survey.surface(*xy.T)
    valid = (
        shapely.contains_xy(poly.buffer(-1), *xy.T)
        & np.isfinite(surface)
        & (surface > survey.ground(*xy.T) + 1.4)
    )
    if valid.sum() < 20:
        return mesh, {
            "status": "insufficient_observed_surface",
            "primary_sites": int(valid.sum()),
            "corroborated_native_sites": 0,
        }
    xy, surface = xy[valid], surface[valid]
    nir = survey.nir(*xy.T) if callable(getattr(survey, "nir", None)) else None
    rgb = survey.color(*xy.T) if callable(getattr(survey, "color", None)) else None
    if nir is None or rgb is None:
        return mesh, {
            "status": "no_vegetation_screen",
            "primary_sites": len(surface),
            "corroborated_native_sites": 0,
        }
    red = np.asarray(rgb, dtype=float)[:, 0]
    nir = np.asarray(nir, dtype=float)
    keep = (red + nir > 0) & (nir - red < 0.28 * (red + nir))
    if keep.sum() < 20:
        return mesh, {
            "status": "insufficient_screened_surface",
            "primary_sites": int(keep.sum()),
            "corroborated_native_sites": 0,
        }
    xy = xy[keep]
    targets, count = native_targets(xy, surface[keep], native)
    candidate, stats = fit_mesh(mesh, xy, targets)
    if stats["primary_sites"] < 20:
        return mesh, {
            **stats,
            "status": "insufficient_mesh_hits",
            "corroborated_native_sites": count,
        }
    old = mesh.vertices[:, 1]
    # Keep each original floor and at least its existing clearance, capped at 0.4 m.
    candidate.vertices[:, 1] = np.maximum(
        candidate.vertices[:, 1], np.minimum(old, old.min() + 0.4)
    )
    return candidate, {**stats, "status": "fitted", "corroborated_native_sites": count}


def select_planar_shell(shell, native, polygon, survey, cells=None):
    """Select a simpler, complete shell using roof and eave observations from construction only."""
    if native is None or len(native.faces) >= len(shell.faces):
        return shell, {"status": "no_simpler_shell"}
    # Both shells must have one flat foundation. Preserve the original ground contact.
    new_bottom = native.bounds[0, 1]
    old_bottom = shell.bounds[0, 1]
    for model, base in ((shell, old_bottom), (native, new_bottom)):
        downward = model.face_normals[:, 1] < -0.5
        levels = model.vertices[model.faces[downward].ravel(), 1]
        if not levels.size or np.max(abs(levels - base)) > 0.01:
            return shell, {"status": "nonflat_foundation"}
    up = native.face_normals[:, 1] > 1e-8
    native_plan = shapely.union_all(
        shapely.polygons(native.triangles[up][:, :, [0, 2]])
    )
    overlap = polygon.intersection(native_plan).area / max(
        polygon.area, native_plan.area
    )
    if overlap < 0.99:
        return shell, {"status": "footprint_disagreement", "overlap": overlap}
    if cells is not None:
        xy, truth = cells[:, :2], cells[:, 2]
    else:
        from .terrain_fit import raster_centers

        xy = raster_centers(polygon.bounds, 1, (0.5, 0.5))
        xy = xy[shapely.contains_xy(polygon.buffer(-0.2), *xy.T)]
        truth = survey.surface(*xy.T)
        color = survey.color(*xy.T)
        nir = survey.nir(*xy.T)
        if color is None or nir is None:
            return shell, {"status": "missing_vegetation_screen"}
        red = np.asarray(color[:, 0], dtype=float)
        nir = np.asarray(nir, dtype=float)
        valid = (
            (red + nir > 0)
            & (nir - red < 0.28 * (nir + red))
            & np.isfinite(truth)
            & (truth > survey.ground(*xy.T) + 2)
        )
        xy, truth = xy[valid], truth[valid]
    if len(xy) < 40:
        return shell, {"status": "insufficient_roof_observations"}
    z = np.array([mesh_heights(model, xy) for model in (shell, native)])
    common = np.isfinite(z).all(axis=0)
    if common.mean() < 0.99:
        return shell, {"status": "measurement_coverage_loss"}
    eaves = shapely.distance(shapely.points(xy), polygon.boundary) < 2
    errors = abs(z - truth)
    stats = {}
    for label, mask in (("eaves", eaves), ("interior", ~eaves)):
        take = common & mask
        if take.sum() < 12:
            return shell, {"status": "insufficient_" + label}
        stats[label] = {
            "cells": int(take.sum()),
            "mae_m": errors[:, take].mean(axis=1).tolist(),
            "p90_m": np.quantile(errors[:, take], 0.9, axis=1).tolist(),
        }
    # Require a material improvement in the roof tail and protect both regions' means.
    p90 = np.quantile(errors[:, common], 0.9, axis=1)
    if p90[0] - p90[1] < 0.20 or any(
        v["mae_m"][1] > v["mae_m"][0] + 0.05 for v in stats.values()
    ):
        return shell, {"status": "retain", **stats}
    replacement = native.copy()
    floor = np.isclose(replacement.vertices[:, 1], new_bottom, rtol=0, atol=0.001)
    if np.min(replacement.vertices[~floor, 1]) <= old_bottom + 0.1:
        return shell, {"status": "insufficient_vertical_clearance"}
    replacement.vertices[floor, 1] = old_bottom
    topology = trimesh.Trimesh(
        vertices=replacement.vertices.copy(),
        faces=replacement.faces.copy(),
        process=False,
    )
    topology.merge_vertices()
    if not topology.is_volume or not topology.nondegenerate_faces().all():
        return shell, {"status": "invalid_native_solid"}
    colors = shell.visual.face_colors
    side_color = colors[np.flatnonzero(abs(shell.face_normals[:, 1]) < 0.01)[0]]
    roof_color = colors[np.argmax(shell.face_normals[:, 1])]
    replacement.visual.face_colors = np.where(up[:, None], roof_color, side_color)
    return replacement, {
        "status": "selected",
        "overlap": overlap,
        "primary_p90_m": p90.tolist(),
        **stats,
    }


def load_roof_cells(directory, grid, guides, survey, map_source):
    directory = Path(directory)
    receipt = json.loads((directory / "source.json").read_bytes())
    snapshot = {
        "map": map_source["responses_sha256"],
        "survey": survey.provenance["primary_lidar"]["snapshot_manifest_sha256"],
    }
    if (
        tuple(receipt["bounds"]) != tuple(grid.bounds)
        or snapshot != receipt["construction_snapshot"]
        or receipt["guide_run_sha256"] != guides.digest
    ):
        raise ValueError("Roof observations do not match this grid and source snapshot")
    with (directory / "cells.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["cells_sha256"]:
            raise ValueError("Roof observation checksum mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            groups = {key: archive[key] for key in archive.files}
    if any(
        v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
        for v in groups.values()
    ):
        raise ValueError("Roof observations must be finite metric XYZ rows")
    return groups, receipt["cells_sha256"]
