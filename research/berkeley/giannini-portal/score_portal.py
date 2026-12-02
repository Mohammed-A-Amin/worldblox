"""After sealing, evaluate fit in a blind photograph and on fixed source/survey depth sites."""

from importlib import import_module

import numpy as np
import shapely
import trimesh
from fit import HERE, NAMES, OUT, camera, w06
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

old_grade = import_module("grade")  # the shared fitter selects the W06 module path


def meshes(reg, placement):
    campus = np.asarray(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    c = w06.read(HERE / "construction.json")
    scene = trimesh.load(OUT / f"giannini-portal-{placement}.glb", force="scene")
    files = {
        "portal": (OUT / f"giannini-portal-{placement}.glb", c["exports"][placement])
    }
    toes = w06.read(w06.HERE / "toe-fit.json")
    key = "exports"
    if placement == "w06":
        files.update(
            {
                k: (w06.ROOT / (k + ".glb"), reg[key][k])
                for k in ["native-relief", "map-flat"]
            }
        )
        rec = w06.read(HERE.parent / "giannini-depth/guard-construction.json")
        files["guarded-stereo"] = (
            OUT.parent / "giannini-depth/stereo-gap-guarded.glb",
            rec["guarded_sha256"],
        )
    else:
        files.update(
            {
                k: (w06.ROOT / (k + "-stereo-controls.glb"), toes[key][k])
                for k in ["native-relief", "map-flat"]
            }
        )
        f = w06.ROOT / "giannini-entrance-studio.glb"
        s = w06.read(w06.HERE / "studio-surface.json")
        files["guarded-stereo"] = (f, s["sha256"])
    geom = {}
    for k, (fp, sha) in files.items():
        if w06.digest(fp) != sha:
            raise ValueError(f"Changed {k}")
        mesh = trimesh.load(fp, force="scene").to_geometry()
        mesh.vertices = (mesh.vertices + campus - reg["world_origin"]) @ np.asarray(
            reg["world_axes"]
        ).T
        geom[k] = mesh
    front = scene.geometry["stone-front"]
    fv = (front.vertices + campus - reg["world_origin"]) @ np.asarray(
        reg["world_axes"]
    ).T
    # The external outline is the fixed scope; keep the real door/windows inside the test.
    union = shapely.union_all(shapely.polygons(fv[front.faces, :2]))
    shell = (
        Polygon(union.exterior)
        if union.geom_type == "Polygon"
        else shapely.union_all([Polygon(p.exterior) for p in union.geoms])
    )
    return geom, shell


def section_score(geom, poly, sites):
    covered = shapely.covers(poly, shapely.points(sites[:, :2]))
    q = sites[covered]
    reports = {}
    for k, m in geom.items():
        # The source's outward normal points toward the front observer. The shared grader returns min.
        t = m.triangles.copy()
        t[:, :, 2] *= -1
        predicted, ambiguous = old_grade.intersect(t, q[:, :2])
        reports[k] = dict(
            old_grade.statistics(q[:, 2], -predicted), ambiguous_over_2mm=ambiguous
        )
    return {"all_envelope_sites": len(sites), "inside_portal": len(q), "grade": reports}


def held_rays(geom, poly, ids, allq, im, reg):
    seen = {p.point3D_id for p in im.points2D if p.has_point3D()}
    use = np.isin(ids, list(seen)) & shapely.covers(poly, shapely.points(allq[:, :2]))
    q = allq[use]
    eye = w06.local_xyz(im.projection_center(), reg)
    direction = q - eye
    dist = np.linalg.norm(direction, axis=1)
    direction /= dist[:, None]
    results = {}
    for k, m in geom.items():
        hit, which, _ = m.ray.intersects_location(
            np.broadcast_to(eye, q.shape), direction, multiple_hits=False
        )
        pred = np.full(len(q), np.nan)
        if len(which):
            pred[which] = np.linalg.norm(hit - eye, axis=1)
        results[k] = {
            "all": len(q),
            "rays_hit": int(np.isfinite(pred).sum()),
            "actual_within_25cm": int((abs(pred - dist) <= 0.25).sum()),
            "premature_over_25cm": int((dist - pred > 0.25).sum()),
            "late_over_25cm": int((pred - dist > 0.25).sum()),
        }
    return results


def main():
    reg = w06.read(w06.HERE / "construction.json")
    c = w06.read(HERE / "construction.json")
    m, shell = meshes(reg, "w06")
    rec, ids, xyz, good = w06.load_split()
    hold = good & (ids % 5 == 0)
    q = w06.local_xyz(xyz[hold], reg)
    ids = ids[hold]
    ok = w06.eligibility(q, reg)
    q = q[ok]
    ids = ids[ok]
    ref = w06.read(HERE / "independent-225.json")["landmarks"]
    wall = w06.read(HERE / "held-marks.json")["marks"]["wall"]
    _, _, project, path = camera(rec, reg, 225)
    scale = np.array([1504 / 1050, 1000 / 698])
    note = w06.read(HERE / "held-marks.json")
    if w06.digest(path) != note["source_sha256"]:
        raise ValueError("Changed held source")
    scene = trimesh.load(OUT / "giannini-portal-w06.glb", force="scene")
    base = np.asarray(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    out = {}
    for k in NAMES:
        object3d = scene.geometry[k + "-reveals"]
        local = (object3d.vertices + base - reg["world_origin"]) @ np.asarray(
            reg["world_axes"]
        ).T
        tree = cKDTree(local)
        out[k] = {}
        for part in ["mouth", "rear"]:
            dist, ix = tree.query(c["openings"][k][part])
            if dist.max() > 3e-5:
                raise ValueError("Corner missing from reopened mesh")
            p = project(local[ix]) * scale
            keys = ["TL", "TR", "BR", "BL"]
            truth = np.array([ref[k][part][a]["xy"] for a in keys])
            known = np.array(
                [
                    ref[k][part][a]["usable_as_independent_3d_corner_projection"]
                    if part == "rear"
                    else ref[k][part][a]["visible"]
                    for a in keys
                ]
            )
            delta = np.linalg.norm(p - truth, axis=1)
            a = Polygon(p)
            b = Polygon(truth)
            out[k][part] = {
                "source_px": p.tolist(),
                "eligible": known.tolist(),
                "grade_error_px": delta[known].tolist(),
                "quad_iou": a.intersection(b).area / a.union(b).area
                if known.all()
                else None,
            }
    wall_p = project(np.asarray(c["wall_rect_corners_local"])) * scale
    wall_ref = np.array([wall[k] for k in ["TL", "TR", "BR", "BL"]])
    out["wall_extrema"] = {
        "projected": wall_p.tolist(),
        "error_px": np.linalg.norm(wall_p - wall_ref, axis=1).tolist(),
    }
    fit = w06.read(w06.HERE / "toe-fit.json")
    source = section_score(m, shell, w06.pool(q, 0.10))
    original_rays = held_rays(
        m, shell, ids, q, rec.find_image_with_name("frame_00225.jpeg"), reg
    )
    earth, earth_shell = meshes(reg, "studio")
    stations = {
        k: section_score(earth, earth_shell, old_grade.airborne(k, reg))
        for k in ["primary_lidar", "evaluation_only_lidar"]
    }
    totals = {}
    for part in ["mouth", "rear"]:
        errors = np.concatenate([out[k][part]["grade_error_px"] for k in NAMES])
        totals[part] = {
            "visible_corners": len(errors),
            "median_px": float(np.median(errors)),
            "mean_px": float(np.mean(errors)),
            "max_px": float(errors.max()),
            "within_5px": int((errors <= 5).sum()),
            "within_10px": int((errors <= 10).sum()),
        }
    result = {
        "construction_sha256": w06.digest(HERE / "construction.json"),
        "blind_marks_sha256": w06.digest(HERE / "independent-225.json"),
        "outer_wall_marks_sha256": w06.digest(HERE / "held-marks.json"),
        "held_camera": path.name,
        "per_opening": out,
        "corner_totals": totals,
        "relative_held_track_sites": source,
        "relative_held_camera_line_of_sight": original_rays,
        "toe_fit_fixed_airborne": stations,
        "initial_footprint_m2": shell.area,
        "toe_scale": fit["world_refit_scale"],
    }
    w06.write(HERE / "results.json", result)
    print(
        totals,
        [out[k]["mouth"]["quad_iou"] for k in NAMES],
        source,
        original_rays,
        flush=True,
    )


if __name__ == "__main__":
    main()
