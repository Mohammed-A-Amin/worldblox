"""Use W12's fixed spatial footprint and per-corner convention for both cheaper sealed arms."""

import numpy as np
import shapely
import trimesh
from construct import HERE, NAMES, OUT, camera, w06
from scipy.spatial import cKDTree
from score_portal import held_rays, meshes, old_grade, section_score
from shapely.geometry import Polygon

W12 = HERE.parent / "giannini-portal"
W12OUT = OUT.parent / "giannini-portal"
KEYS = ("TL", "TR", "BR", "BL")


def arm(mode):
    if mode == "W12":
        return w06.read(W12 / "construction.json"), W12OUT
    return w06.read(HERE / (mode + "-construction.json")), OUT / mode


def load_asset(data, path, placement, base, ax, reg):
    file = path / f"giannini-portal-{placement}.glb"
    if w06.digest(file) != data["exports"][placement]:
        raise ValueError("Changed sealed source")
    scene = trimesh.load(file, force="scene", process=False)
    geo = scene.to_geometry()
    geo.vertices = (geo.vertices + base - reg["world_origin"]) @ ax.T
    return scene, geo


def labels(i):
    if i == 225:
        a = w06.read(W12 / "independent-225.json")["landmarks"]
        return {
            k: {
                p: {
                    j: v["xy"]
                    for j, v in a[k][p].items()
                    if v[
                        "visible"
                        if p == "mouth"
                        else "usable_as_independent_3d_corner_projection"
                    ]
                }
                for p in ["mouth", "rear"]
            }
            for k in NAMES
        }, [1504, 1000]
    if i == 42:
        a = w06.read(HERE / "fresh-42.json")
        return {
            k: {
                p: {j: v["xy"] for j, v in a["landmarks"][k][p].items() if v["usable"]}
                for p in ["mouth", "rear"]
            }
            for k in NAMES
        }, a["dimensions_px"]
    a = w06.read(HERE / "held-218.json")
    return a["labels"], a["image_size"]


def eval_corners(rec, reg, arm_scene, raw, i, base):
    truth, size = labels(i)
    _, _, px, _ = camera(rec, reg, i)
    out = {}
    for name in NAMES:
        out[name] = {}
        for side in ("mouth", "rear"):
            refs = truth.get(name, {}).get(side, {})
            v = raw["openings"].get(name, {}).get(side)
            if v is None:
                out[name][side] = {
                    "eligible": list(refs),
                    "scored": [],
                    "missing": list(refs),
                    "errors_px": [],
                    "iou": None,
                }
                continue
            mesh = (
                arm_scene.geometry.get(name + "-reveals")
                if raw["openings"].get(name, {}).get("rear") is not None
                else arm_scene.geometry.get("stone-front")
            )
            world = (mesh.vertices + base - reg["world_origin"]) @ np.array(
                reg["world_axes"]
            ).T
            dd, ix = cKDTree(world).query(v)
            if dd.max() > 3e-5:
                raise ValueError("Published opening differs from reopened native mesh")
            uv = px(world[ix]) * np.array(size) / [1050, 698]
            usable = {
                k: p for k, p in refs.items() if np.isfinite(uv[KEYS.index(k)]).all()
            }
            errors = [
                float(np.linalg.norm(uv[KEYS.index(key)] - p))
                for key, p in usable.items()
            ]
            iou = None
            if len(usable) == 4:
                poly = Polygon([refs[k] for k in KEYS])
                pred = Polygon(uv)
                iou = float(poly.intersection(pred).area / poly.union(pred).area)
            out[name][side] = {
                "eligible": list(refs),
                "scored": list(usable),
                "missing": list(set(refs) - set(usable)),
                "errors_px": errors,
                "iou": iou,
                "uv": [
                    [float(v) if np.isfinite(v) else None for v in point]
                    for point in uv
                ],
            }
    tots = {}
    for side in ("mouth", "rear"):
        a = np.array([v for n in NAMES for v in out[n][side]["errors_px"]])
        eligible = sum(len(out[n][side]["eligible"]) for n in NAMES)
        tots[side] = {
            "eligible": eligible,
            "scored": len(a),
            "within_5": int((a <= 5).sum()),
            "within_10": int((a <= 10).sum()),
            "mean_px": float(a.mean()) if len(a) else None,
            "median_px": float(np.median(a)) if len(a) else None,
        }
    return {"openings": out, "totals": tots}


def main(output=None):
    reg = w06.read(w06.HERE / "construction.json")
    rec, ids, xyz, good = w06.load_split()
    mask = good & (ids % 5 == 0)
    q = w06.local_xyz(xyz[mask], reg)
    ids = ids[mask]
    inside = w06.eligibility(q, reg)
    q = q[inside]
    ids = ids[inside]
    tests = w06.pool(q, 0.10)
    base = np.asarray(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    ax = np.array(reg["world_axes"])
    modes = {}
    scenes = {}
    models = {}
    earth = {}
    _, shell = meshes(reg, "w06")
    _, earth_shell = meshes(reg, "studio")
    for mode in ["W12", "A", "B"]:
        r, p = arm(mode)
        modes[mode] = r
        scenes[mode], models[mode] = load_asset(r, p, "w06", base, ax, reg)
        _, earth[mode] = load_asset(r, p, "studio", base, ax, reg)
    view_grades = {
        i: {
            mode: eval_corners(rec, reg, scenes[mode], data, i, base)
            for mode, data in modes.items()
        }
        for i in [225, 42, 218]
    }
    costs = {
        mode: {
            "marks": sum(r["source_image_marks"].values())
            if mode == "W12"
            else r["anchor_marks"],
            "source_annotated_images": 3 if mode == "W12" else 1,
            "recess_m": {n: r["openings"].get(n, {}).get("recess_m") for n in NAMES},
            "triangles": sum(len(m.faces) for m in scenes[mode].geometry.values()),
            "parts": len(scenes[mode].geometry),
        }
        for mode, r in modes.items()
    }
    spatial = section_score(models, shell, tests)
    q_common = tests[shapely.covers(shell, shapely.points(tests[:, :2]))]
    predictions = {}
    for mode, m in models.items():
        f = m.triangles.copy()
        f[:, :, 2] *= -1
        z, _ = old_grade.intersect(f, q_common[:, :2])
        predictions[mode] = -z
    common = np.logical_and.reduce([np.isfinite(a) for a in predictions.values()])
    shared = {
        k: old_grade.statistics(q_common[common, 2], a[common])
        for k, a in predictions.items()
    }
    rays = held_rays(
        models, shell, ids, q, rec.find_image_with_name("frame_00225.jpeg"), reg
    )
    earth_g = {
        k: section_score(earth, earth_shell, old_grade.airborne(k, reg))
        for k in ["primary_lidar", "evaluation_only_lidar"]
    }
    write = {
        "scope": "W12 shared preexisting physical footprint in each placement, including all open apertures. W12 originals and triangulated model entered only post-seal. Not a measured absolute physical doorway-depth ground truth. A extra view218 labels arm author; 42 annotated independently elsewise unseen; all poses from shared calibrated camera solution.",
        "source_protocol_sha256": w06.digest(HERE / "protocol.md"),
        "candidate_glb_sha256": {k: r["exports"] for k, r in modes.items()},
        "costs": costs,
        "views": view_grades,
        "relative_shape": spatial,
        "shared_shape_sites": shared,
        "relative_225_rays": rays,
        "earth_fixed_footprint": earth_g,
    }
    w06.write(output or HERE / "results.json", write)
    print("costs", costs, "shape", spatial, "rays", rays, flush=True)
    for i, x in view_grades.items():
        print(i, [(k, v["totals"]) for k, v in x.items()])
    print("earth", earth_g)


if __name__ == "__main__":
    main()
