"""Localize withheld tripod views to frozen sparse components using only cross-vantage tracks."""

import hashlib
import json
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np
import pycolmap as pc
from prepare import BUILD, HERE, write


def run_query():
    split = json.loads((HERE / "rig-split.json").read_bytes())
    images = BUILD / "query"
    images.mkdir(exist_ok=True)
    for row in split["reserved_for_future_review"]:
        n = row["sha1"] + ".jpg"
        if not (images / n).exists():
            shutil.copyfile(BUILD / "source-images" / n, images / n)
    dbpath = BUILD / "query.db"
    if not dbpath.exists():
        pc.extract_features(
            dbpath,
            images,
            extraction_options={"max_image_size": 2000, "num_threads": 4},
            device=pc.Device.cpu,
        )
    db = pc.Database.open(dbpath)
    queries = {}
    for im in db.read_all_images():
        xy = np.asarray(db.read_keypoints(im.image_id)[:, :2], float)
        features = np.asarray(db.read_descriptors(im.image_id).data, "f4")
        queries[im.name] = (xy, features)
    return queries


def matcher(desc):
    m = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
    m.add([np.asarray(desc, "f4")])
    m.train()
    return m


def prepare_model(rec, db, mapping):
    xyz = {}
    track_vantages = Counter()
    for pid, pt in rec.points3D.items():
        stations = {
            mapping[rec.image(e.image_id).name]["vantage"] for e in pt.track.elements
        }
        track_vantages[len(stations)] += 1
        if len(stations) >= 2:
            xyz[pid] = pt.xyz
    matchers = []
    focal = []
    for image_id in rec.reg_image_ids():
        im = rec.image(image_id)
        pids = {
            j: p.point3D_id
            for j, p in enumerate(im.points2D)
            if p.has_point3D() and p.point3D_id in xyz
        }
        f = np.asarray(db.read_descriptors(image_id).data)
        matchers.append((matcher(f), pids))
        focal.append(float(rec.camera(im.camera_id).mean_focal_length()))
    return xyz, matchers, dict(track_vantages), focal


def resection(query, xyz, matchers):
    xy, desc = query
    votes = defaultdict(list)
    for m, mapped in matchers:
        for pair in m.knnMatch(desc, k=2):
            if len(pair) < 2:
                continue
            a, b = pair
            if a.distance < 0.75 * b.distance and a.trainIdx in mapped:
                votes[a.queryIdx, mapped[a.trainIdx]].append(a.distance / b.distance)
    ranked = sorted(votes, key=lambda key: (-len(votes[key]), min(votes[key]), key))
    pts2 = []
    pts3 = []
    used_queries = set()
    used_pts = set()
    for qi, pi in ranked:
        if qi not in used_queries and pi not in used_pts:
            used_queries.add(qi)
            used_pts.add(pi)
            pts2.append(xy[qi])
            pts3.append(xyz[pi])
    points = np.asarray(pts2)
    space = np.asarray(pts3)
    r = {"unique_correspondences": len(points), "accepted": False, "inliers": 0}
    if len(points) < 12:
        return r
    camera = pc.Camera.create_from_model_name(0, "SIMPLE_PINHOLE", 768, 640, 480)
    fit = pc.estimate_and_refine_absolute_pose(
        points,
        space,
        camera,
        estimation_options={
            "estimate_focal_length": True,
            "ransac": {"max_error": 4.0, "random_seed": 42},
        },
        refinement_options={"refine_focal_length": True},
    )
    if fit is None:
        return r
    mask = fit["inlier_mask"]
    old = points[mask]
    z = fit["cam_from_world"] * space[mask]
    proj = camera.img_from_cam(z)
    e = np.linalg.norm(proj - old, axis=1)
    f = camera.mean_focal_length()
    spread = np.ptp(old, axis=0)
    r.update(
        inliers=len(old),
        median_reproj_px=float(np.median(e)),
        span_px=spread.tolist(),
        focal_px=float(f),
        accepted=bool(
            len(old) >= 12
            and min(spread / [640, 480]) >= 0.25
            and np.median(e) <= 3
            and 160 <= f <= 2560
        ),
    )
    return r


def counts(db, mapping):
    dbid = {im.image_id: im.name for im in db.read_all_images()}
    pairs, ns = db.read_two_view_geometry_num_inliers()
    total = Counter()
    top = {}
    for pair, n in zip(pairs, ns, strict=True):
        i, j = pc.pair_id_to_image_pair(pair)
        a, b = (mapping[dbid[k]] for k in (i, j))
        kind = "within_vantage" if a["vantage"] == b["vantage"] else "across_vantage"
        if n >= 15:
            total[kind] += 1
        key = "-".join(map(str, sorted([a["vantage"], b["vantage"]])))
        top[key] = max(top.get(key, 0), int(n))
    return {
        "verified_pairs_at_least_15_inliers": dict(total),
        "maximum_inliers_by_vantage_pair": top,
    }


def main():
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    queries = run_query()
    outcome = {}
    for arm in ("center", "rig"):
        source = BUILD / arm
        raw = json.loads((source / "result.json").read_bytes())
        spl = json.loads((HERE / f"{arm}-split.json").read_bytes())
        mapping = {
            a["sha1"] + ".jpg": a
            for a in spl["construction"] + spl["reserved_for_future_review"]
        }
        db = pc.Database.open(source / "colmap.db")
        sections = []
        for c in raw["components"]:
            rec = pc.Reconstruction(source / c["reconstruction_directory"])
            xyz, ms, track_hist, focals = prepare_model(rec, db, mapping)
            registered = [mapping[rec.image(i).name] for i in rec.reg_image_ids()]
            results = {}
            for name, q in queries.items():
                results[mapping[name]["file"]] = resection(q, xyz, ms)
            accepted = [v for v, p in results.items() if p["accepted"]]
            sections.append(
                {
                    "component": c["component"],
                    "registered_names": c["registered"],
                    "registered_images": len(registered),
                    "distinct_training_vantages": sorted(
                        {r["vantage"] for r in registered}
                    ),
                    "registered_sensors": sorted({r["sensor"] for r in registered}),
                    "training_point_count": c["sparse_points"],
                    "eligible_cross_vantage_points": len(xyz),
                    "training_track_vantage_hist": track_hist,
                    "mean_track_length": c["mean_track_length"],
                    "mean_training_reproj_px": c["mean_reprojection_px"],
                    "fitted_focal_range_px": [min(focals), max(focals)],
                    "reserved_results": results,
                    "reserved_accepted": len(accepted),
                    "reserved_vantages_accepted": sorted(
                        {int(v.split("/")[-1][:-4]) for v in accepted}
                    ),
                }
            )
        outcome[arm] = {
            "construction_images": len(spl["construction"]),
            "possible_training_vantages": 12,
            "reserve_images": len(queries),
            "calibration": "uncalibrated SfM similarity frame; no source metric pose or measured tripod baseline",
            "construction_sha256": hashlib.sha256(
                (source / "result.json").read_bytes()
            ).hexdigest(),
            "components": sections,
            **counts(db, mapping),
        }
        write(HERE / f"{arm}-grade.json", outcome[arm])
        print(
            arm,
            [
                (
                    c["registered_images"],
                    len(c["distinct_training_vantages"]),
                    c["training_point_count"],
                    c["eligible_cross_vantage_points"],
                    c["reserved_accepted"],
                )
                for c in sections
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
