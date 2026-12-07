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
    """Checked native solids in the regional frame, read only as fitting evidence."""

    def __init__(self, directory, map_source, survey, origin, *, allow_glb=True):
        self.directory = Path(directory)
        raw = (self.directory / "run.json").read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        info = json.loads(raw)
        self.model_format = info.get("model_format", "glb")
        if self.model_format not in {"npz", "glb"} or (self.model_format == "glb" and not allow_glb):
            raise ValueError("Native compilation requires NPZ roof guides prepared from Roofer CityJSON")
        construction = {
            "map": map_source.get("responses_sha256"),
            "survey": survey.provenance.get("primary_lidar", {}).get(
                "snapshot_manifest_sha256"
            ),
        }
        image = survey.provenance.get("naip", {})
        image_digest = image.get("sha256") if isinstance(image, dict) else None
        compatible_imagery = (not image and info.get("imagery_sha256") is None
                              or bool(image_digest) and info.get("imagery_sha256") == image_digest)
        if (
            not all(construction.values())
            or info["construction_snapshot"] != construction
            or not compatible_imagery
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
        filename = self.directory / "models" / (ident + "." + self.model_format)
        raw = filename.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Native roof file changed for {ident}")
        if self.model_format == "npz":
            with np.load(BytesIO(raw), allow_pickle=False) as arrays:
                mesh = trimesh.Trimesh(vertices=arrays["vertices"], faces=arrays["faces"], process=False)
        else:
            mesh = trimesh.load(BytesIO(raw), file_type="glb", force="mesh", process=False)
        mesh.apply_translation(self.origin)
        return mesh


def store_guide_arrays(path, mesh):
    """Use the established roof-guide coordinate precision without a rendering format."""
    np.savez_compressed(path, vertices=mesh.vertices.astype("<f4"), faces=mesh.faces.astype("<u4"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def roof_observation_mask(survey, xy):
    """Use the adapter's lidar support screen or its existing spectral screen."""
    support = getattr(survey, "roof_support", None)
    if callable(support) and (screened := support(*xy.T)) is not None:
        return screened
    nir = survey.nir(*xy.T) if callable(getattr(survey, "nir", None)) else None
    rgb = survey.color(*xy.T) if nir is not None and callable(getattr(survey, "color", None)) else None
    if rgb is None:
        return None
    red = np.asarray(rgb, dtype=float)[:, 0]
    return (red + nir > 0) & (nir - red < .28 * (red + nir))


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
    keep = roof_observation_mask(survey, xy)
    if keep is None:
        return mesh, {
            "status": "no_vegetation_screen",
            "primary_sites": len(surface),
            "corroborated_native_sites": 0,
        }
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


def regularize_roof_plane(mesh, polygon, survey, tags):
    """Use a supported low-slope roof plane while preserving the shell footprint and base."""
    if tags.get("roof:shape", "flat") != "flat" or tags.get("roof:height"):
        return mesh, {"status": "mapped_roof_profile"}
    from .terrain_fit import raster_centers

    spacing = max(.65, np.sqrt(polygon.area / 3500))
    xy = raster_centers(polygon.bounds, spacing, (.5, .5))
    xy = xy[shapely.contains_xy(polygon.buffer(-.45), *xy.T)]
    if len(xy) < 40:
        return mesh, {"status": "insufficient_roof_coverage"}
    y = survey.surface(*xy.T)
    screen = roof_observation_mask(survey, xy)
    if screen is None:
        return mesh, {"status": "missing_vegetation_screen"}
    keep = np.isfinite(y) & (y > survey.ground(*xy.T) + 2) & screen
    xy, y = xy[keep], y[keep]
    if len(y) < 40 or shapely.multipoints(xy).convex_hull.area < .48 * polygon.area:
        return mesh, {"status": "insufficient_roof_coverage", "cells": len(y)}

    center = xy.mean(axis=0)
    design = np.c_[xy - center, np.ones(len(xy))]
    # Split spatially interleaved observations before fitting and testing the plane.
    cell = np.rint((xy - xy.min(axis=0)) / spacing).astype(int)
    check = (cell[:, 0] + 2 * cell[:, 1]) % 4 == 0
    fit, observed = design[~check], y[~check]
    if len(fit) < 25 or check.sum() < 10:
        return mesh, {"status": "insufficient_split_coverage"}
    weights = np.ones(len(observed))
    for _ in range(6):
        plane = np.linalg.lstsq(fit * weights[:, None], observed * weights, rcond=None)[0]
        weights = np.sqrt(np.minimum(1, .18 / np.maximum(abs(fit @ plane - observed), 1e-8)))
    residual = y - design @ plane
    if np.linalg.norm(plane[:2]) > .15 or np.quantile(abs(residual[check]), .9) > .50:
        return mesh, {"status": "multiple_or_steep_roof_surfaces"}
    for outliers in (residual > .66, residual < -.66):
        if outliers.sum() >= 5 and max(cKDTree(xy[outliers]).query_ball_point(
                xy[outliers], 1.8, return_length=True)) >= 5:
            return mesh, {"status": "supported_roof_step"}

    old = mesh_heights(mesh, xy[check])
    common = np.isfinite(old)
    eaves = (shapely.distance(shapely.points(xy[check]), polygon.boundary) < 1.8) & common
    interior = common & ~eaves
    if common.mean() < .98 or eaves.sum() < 4 or interior.sum() < 4:
        return mesh, {"status": "insufficient_eave_or_interior_coverage"}
    error = np.stack([abs(old - y[check]), abs(residual[check])])
    p90 = np.quantile(error[:, common], .9, axis=1)
    if (p90[1] > p90[0] + .035 or any(
            error[1, mask].mean() > error[0, mask].mean() + .045
            for mask in (eaves, interior))):
        return mesh, {"status": "retained_observed_shell", "paired_p90_m": p90.tolist()}
    upward = mesh.face_normals[:, 1] > 1e-8
    roof = np.unique(mesh.faces[upward])
    if not len(roof):
        return mesh, {"status": "no_exposed_roof"}
    v = mesh.vertices[roof]
    next_y = (v[:, [0, 2]] - center) @ plane[:2] + plane[2]
    if next_y.min() < mesh.bounds[0, 1] + 2 or abs(next_y - v[:, 1]).max() < .10:
        return mesh, {"status": "no_material_supported_change"}
    result = mesh.copy()
    result.vertices[roof, 1] = next_y
    return result, {"status": "selected", "paired_p90_m": p90.tolist(),
                    "check_cells": int(common.sum()), "eave_cells": int(eaves.sum()),
                    "roof_slope": float(np.linalg.norm(plane[:2])),
                    "max_movement_m": float(abs(next_y - v[:, 1]).max())}


def regularize_roof_eaves(mesh, polygon, survey, tags):
    """Transfer corroborated near-edge heights to eaves of multi-level roofs."""
    if tags.get("roof:shape", "flat") != "flat" or tags.get("roof:height"):
        return mesh, {"status": "mapped_roof_profile"}
    roof = np.unique(mesh.faces[mesh.face_normals[:, 1] > 1e-8])
    xy = mesh.vertices[roof][:, [0, 2]]
    ring = np.asarray(shapely.orient_polygons(polygon).exterior.coords)
    shifts = np.zeros(len(xy))
    checks = []
    for a, b in zip(ring[:-1], ring[1:]):
        span = np.linalg.norm(b-a)
        if span < 6:
            continue
        along = (b-a)/span
        inside = np.array([-along[1], along[0]])
        station = (xy-a) @ along
        edge = np.flatnonzero((abs((xy-a) @ inside) < .02) & (station > 1) & (station < span-1))
        if not len(edge):
            continue
        offsets = np.array([s*along + d*inside for s in (-.55, 0, .55) for d in (.85, 1.35, 1.85)])
        probes = xy[edge, None, :] + offsets
        flat = probes.reshape(-1, 2)
        z = survey.surface(*flat.T)
        screen = roof_observation_mask(survey, flat)
        if screen is None:
            continue
        valid = shapely.contains_xy(polygon, *flat.T) & screen & (z > survey.ground(*flat.T)+2)
        observed = np.where(valid, z, np.nan).reshape(len(edge), -1)
        for j, values in zip(edge, observed):
            # Keep both roof steps and unobserved spans. Only adjust locally consistent runs.
            fitted, held = values[[0, 1, 3, 4, 6, 7]], values[[2, 5, 8]]
            if np.isfinite(fitted).sum() < 5 or not np.isfinite(held).all():
                continue
            level = np.nanmedian(fitted)
            if np.nanmax(abs(fitted-level)) > .45 or max(abs(held-level)) > .55:
                continue
            delta = level - mesh.vertices[roof[j], 1]
            if .16 <= abs(delta) <= 1.45:
                shifts[j] = np.clip(delta, -.72, .72)
                checks.append((xy[j] + 1.85*inside, held[1]))
    if len(checks) < 3:
        return mesh, {"status": "insufficient_eave_support"}
    candidate = mesh.copy()
    candidate.vertices[roof, 1] += shifts
    samples, truth = zip(*checks)
    errors = [abs(mesh_heights(model, np.asarray(samples))-truth) for model in (mesh, candidate)]
    if not all(np.isfinite(e).all() for e in errors) or errors[1].mean() > errors[0].mean() + .015:
        return mesh, {"status": "retained_eave"}
    return candidate, {"status": "selected", "vertices": int(np.count_nonzero(shifts)),
                       "max_movement_m": float(abs(shifts).max()),
                       "paired_near_edge_mae_m": [float(e.mean()) for e in errors]}


def fit_eave_levels(mesh, polygon, survey, tags):
    """Fit simple eave runs where near-edge samples support distinct parapet levels."""
    if tags.get("roof:shape", "flat") != "flat" or tags.get("roof:height"):
        return mesh, {"status": "mapped_roof_profile"}
    roof = np.unique(mesh.faces[mesh.face_normals[:,1]>1e-8])
    xy = mesh.vertices[roof][:,[0,2]]
    ring = np.asarray(shapely.orient_polygons(polygon).exterior.coords)
    y = mesh.vertices[roof,1].copy()
    accepted = []
    for a,b in zip(ring[:-1],ring[1:]):
        length = np.linalg.norm(b-a)
        if length < 10:
            continue
        along = (b-a)/length
        inward = np.array([-along[1],along[0]])
        station = (xy-a)@along
        near_edge = (abs((xy-a)@inward)<.015) & (station>.035) & (station<length-.035)
        if near_edge.sum()<4:
            continue
        stations = np.arange(.6,length-.55,.58)
        coordinates = a+stations[:,None]*along
        first, second = coordinates+.64*inward, coordinates+.87*inward
        samples = survey.surface(*first.T)
        other = survey.surface(*second.T)
        screen = roof_observation_mask(survey, first)
        if screen is None:
            continue
        good = ((samples>survey.ground(*first.T)+2.2) & screen & shapely.contains_xy(polygon,*second.T)
                & (abs(other-samples)<.85))
        train = good & (np.arange(len(stations))%3!=1)
        test = good & ~train
        if train.sum()<10 or test.sum()<5 or good.mean()<.68:
            continue
        t,z = stations[train],samples[train]
        level = float(np.median(z))
        # One step is allowed on a single mapped wall when both spans have evidence.
        best = (float(np.mean(abs(z-level))), [0.,length], [level])
        for k in range(5,len(z)-4):
            boundary = .5*(t[k-1]+t[k])
            if boundary<3.7 or boundary>length-3.7:
                continue
            lower, upper = float(np.median(z[:k])), float(np.median(z[k:]))
            if abs(lower-upper)<.48:
                continue
            error = (abs(z[:k]-lower).sum()+abs(z[k:]-upper).sum())/len(z)+.10
            if error<best[0]:
                best=(error,[0.,boundary,length],[lower,upper])
        _, limits, heights = best
        tested = np.take(heights,np.searchsorted(limits[1:-1],stations[test]))
        test_error=abs(tested-samples[test])
        if np.quantile(test_error,.8)>.34:
            continue
        vertices = np.flatnonzero(near_edge)
        target = np.take(heights,np.searchsorted(limits[1:-1],station[vertices]))
        if abs(y[vertices]-target).max()>1.24:
            continue
        candidate = mesh.copy()
        candidate.vertices[roof,1]=y
        before = mesh_heights(candidate,coordinates[test]+.08*inward)
        candidate.vertices[roof[vertices],1]=target
        after = mesh_heights(candidate,coordinates[test]+.08*inward)
        truth=samples[test]
        paired=np.isfinite(before)&np.isfinite(after)
        if paired.sum()<5:
            continue
        history=[float(abs(v[paired]-truth[paired]).mean()) for v in (before,after)]
        if history[1]>history[0]-.025:
            continue
        y[vertices]=target
        accepted.append(dict(length_m=float(length),limits_m=limits,levels_m=heights,
                             check_cells=int(paired.sum()),near_edge_mae_m=history))
    if not accepted:
        return mesh, {"status":"retained_eaves"}
    candidate=mesh.copy()
    candidate.vertices[roof,1]=y
    return candidate, {"status":"selected","wall_runs":accepted}


def resolve_local_roof_heights(mesh, polygon, survey, tags):
    """Split under-resolved roof faces around dense observations, keeping shared edges fixed."""
    if polygon.area < 65 or tags.get("roof:shape", "flat") != "flat" or tags.get("roof:height"):
        return mesh, {"status": "ineligible"}
    from .terrain_fit import raster_centers

    xy = raster_centers(polygon.bounds, .85, (.5, .5))
    xy = xy[shapely.contains_xy(polygon.buffer(-1.1), *xy.T)]
    if len(xy) < 35:
        return mesh, {"status": "insufficient_samples"}
    screen = roof_observation_mask(survey, xy)
    if screen is None:
        return mesh, {"status": "missing_vegetation_screen"}
    levels = survey.surface(*xy.T)
    use = np.isfinite(levels) & (levels>survey.ground(*xy.T)+2) & screen
    xy, levels = xy[use], levels[use]
    if len(xy) < 35:
        return mesh, {"status": "insufficient_screened_samples"}
    test = ((np.rint((xy[:, 0]-.5)/.85)+np.rint((xy[:,1]-.5)/.85)) % 3 == 1)
    samples, heights = xy[~test], levels[~test]
    if len(samples) < 12 or test.sum() < 10:
        return mesh, {"status": "insufficient_split_samples"}
    old = mesh_heights(mesh, samples)
    distance, near = cKDTree(samples).query(samples, k=3)
    local = heights[near]
    target = np.median(local, axis=1)
    residual = abs(target-old)
    use = (distance[:, -1]<1.65) & (np.ptp(local, axis=1)<.70) & (residual>.40)
    if use.sum() < 3:
        return mesh, {"status": "no_supported_local_relief"}
    good = np.flatnonzero(use)
    top = np.flatnonzero(mesh.face_normals[:,1] > 1e-8)
    triangles = shapely.polygons(mesh.triangles[top][:, :, [0, 2]])
    pts, index = shapely.STRtree(triangles).query(shapely.points(samples[good]), predicate="within")
    ordered = np.lexsort((good[pts], -residual[good[pts]], index))
    picks = {}
    for k in ordered:
        face = int(top[index[k]])
        point = good[pts[k]]
        if face not in picks and triangles[index[k]].boundary.distance(shapely.Point(samples[point]))>.24:
            picks[face] = point
    if len(picks) < 3:
        return mesh, {"status": "no_supported_face_splits"}
    selection = list(picks)
    extra = np.asarray(list(picks.values()))
    positions = np.c_[samples[extra,0], target[extra], samples[extra,1]]
    a,b,c = mesh.faces[selection].T
    center = np.arange(len(extra)) + len(mesh.vertices)
    keep = np.setdiff1d(np.arange(len(mesh.faces)), selection)
    faces = np.vstack((mesh.faces[keep], np.c_[a,b,center], np.c_[b,c,center], np.c_[c,a,center]))
    candidate = trimesh.Trimesh(np.vstack((mesh.vertices,positions)), faces, process=False)
    candidate.visual.face_colors = mesh.visual.face_colors[np.r_[keep,np.tile(selection,3)]]
    errors = [abs(mesh_heights(model,xy[test])-levels[test]) for model in (mesh,candidate)]
    common = np.isfinite(errors).all(axis=0)
    if common.mean() < .99:
        return mesh, {"status": "coverage_loss"}
    before,after = np.asarray(errors)[:,common]
    if after.mean() > before.mean()-.008 or np.quantile(after,.9) > np.quantile(before,.9)+.012:
        return mesh, {"status": "retained_original_faces"}
    return candidate, {"status": "selected", "split_faces": len(extra), "check_cells": int(common.sum()),
                       "paired_interior_mae_m": [float(before.mean()),float(after.mean())]}


def stabilize_rough_roof(mesh, polygon, survey, tags):
    """Reduce small unsupported folds while protecting mapped roof profiles and broad form."""
    if tags.get("roof:shape", "flat") != "flat" or tags.get("roof:height") or polygon.area < 60:
        return mesh, {"status":"ineligible"}
    from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter
    from .terrain_fit import raster_centers

    upward = mesh.face_normals[:,1] > 1e-6
    bins = mesh.area_faces[upward]
    steep = mesh.face_normals[upward,1] < .83
    if not bins.size or bins[steep].sum() < .065*bins.sum():
        return mesh, {"status":"coherent"}
    samples = raster_centers(polygon.bounds,1.,(.5,.5))
    shape = (len(np.unique(samples[:,1])),len(np.unique(samples[:,0])))
    raw = survey.surface(*samples.T)
    support = roof_observation_mask(survey,samples)
    if support is None:
        return mesh, {"status":"missing_lidar_support"}
    good = (shapely.contains_xy(polygon.buffer(-.55),*samples.T) & support & np.isfinite(raw)
            & (raw>survey.ground(*samples.T)+2.1))
    if good.sum()<30:
        return mesh, {"status":"insufficient_surface_cells"}
    y = raw.reshape(shape)
    holes = ~good.reshape(shape)
    nearest = distance_transform_edt(holes,return_distances=False,return_indices=True)
    close = y[tuple(nearest)]
    roof = np.unique(mesh.faces[upward])
    xy = mesh.vertices[roof][:,[0,2]]
    from scipy.ndimage import map_coordinates

    grid = (xy-samples[0])[:,::-1].T
    old = mesh.vertices[roof,1]
    held = good & (np.arange(len(good))%3==1)
    truth = raw[held]
    before = mesh_heights(mesh,samples[held])
    old_steep = bins[steep].sum()/bins.sum()
    chosen, receipt = mesh, {"status":"retained_measured_shape"}
    steepest_allowed = old_steep*.8
    # A larger window is reserved for the very rough roofs on wide footprints.
    # Keep broader slopes intact by accepting only candidates within an error budget.
    extent = min(np.ptp(samples[:,0]),np.ptp(samples[:,1]))
    windows = ((5,.86,4.5,.22),)
    if old_steep>.27 and extent>18:
        windows += ((9,1.25,7.,.35),)
    for width,sigma,maximum,tolerance in windows:
        smooth = gaussian_filter(median_filter(close,size=width),sigma=sigma)
        filtered = map_coordinates(smooth,grid,order=1,mode="nearest")
        candidate = mesh.copy()
        correction = np.clip(filtered-old,-maximum,maximum)
        candidate.vertices[roof,1] = np.maximum(old+correction,mesh.bounds[0,1]+2.)
        if not candidate.is_volume:
            continue
        after = mesh_heights(candidate,samples[held])
        common = np.isfinite(before)&np.isfinite(after)
        if common.sum()<12 or common.mean()<.99:
            continue
        error = [float(np.median(abs(h[common]-truth[common]))) for h in (before,after)]
        up = candidate.face_normals[:,1]>1e-6
        areas = candidate.area_faces[up]
        steepness = float(areas[candidate.face_normals[up,1]<.83].sum()/areas.sum())
        if steepness>steepest_allowed or error[1]>error[0]+tolerance:
            continue
        chosen = candidate
        steepest_allowed = steepness
        receipt = {"status":"selected","paired_cells":int(common.sum()),"filter_width_m":width,
                   "median_error_m":error,"steep_area_fraction":[float(old_steep),steepness]}
    return chosen,receipt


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
        screen = roof_observation_mask(survey, xy)
        if screen is None:
            return shell, {"status": "missing_vegetation_screen"}
        valid = (
            screen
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
