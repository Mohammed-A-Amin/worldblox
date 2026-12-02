"""Grade visible exterior details on one exact GLB against registered photo observations."""

import json
import re
import sqlite3
from collections import Counter
from copy import deepcopy
from fnmatch import fnmatchcase
from functools import cached_property
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Expected a lowercase SHA-256")
    return value


class FacadeArtifact:
    """Read one immutable snapshot. All building evaluations can share its scene and digest."""

    def __init__(self, path):
        self.path = Path(path)
        self._bytes = self.path.read_bytes()
        self.sha256 = sha256(self._bytes).hexdigest()

    @cached_property
    def scene(self):
        return trimesh.load(
            BytesIO(self._bytes), file_type="glb", force="scene", process=False
        )


def empty_facade_packet(feature_id, faces, model_sha256):
    return {
        "schema": "worldblox.facades/1",
        "feature_id": feature_id,
        "faces": list(faces),
        "target": {
            "sha256": _digest(model_sha256),
            "nodes": [],
            "origin_east_up_south_m": None,
        },
        "construction_photos": [],
        "aperture_node_globs": [],
        "views": [],
    }


def load_facade_packet(packet):
    if isinstance(packet, (str, Path)):
        path = Path(packet)
        item = json.loads(path.read_text())
        for v in item["views"]:
            if "path" in v["annotation"]:
                v["annotation"]["path"] = str(
                    (path.parent / v["annotation"]["path"]).resolve()
                )
        return item
    return deepcopy(packet)


def retarget_facade_packet(packet, *, model_sha256, node_names, origin_east_up_south_m):
    """Bind existing observations to an explicitly chosen export. Measurements always rerun."""
    spec = load_facade_packet(packet)
    spec["target"] = {
        "sha256": _digest(model_sha256),
        "nodes": list(node_names),
        "origin_east_up_south_m": list(origin_east_up_south_m),
    }
    return spec


def _annotation(view):
    annotation = view["annotation"]
    if "path" in annotation:
        content = Path(annotation["path"]).read_bytes()
    else:
        content = json.dumps(
            annotation["data"], sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    if sha256(content).hexdigest() != _digest(annotation["sha256"]):
        raise ValueError("Annotation hash mismatch for " + view["id"])
    data = json.loads(content)
    if data["original_sha256"] != _digest(view["photo"]["sha256"]):
        raise ValueError("Photo identity differs from annotation")
    return data


def _finite(values, shape, label):
    a = np.asarray(values, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Invalid {label}")
    return a


def _pixels(values, size, label):
    xy = np.asarray(values, dtype=float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or len(xy) == 0
        or not np.isfinite(xy).all()
        or np.any(xy < 0)
        or np.any(xy >= size)
        or not np.equal(xy, np.rint(xy)).all()
    ):
        raise ValueError(f"Invalid or out-of-frame pixels for {label}")
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError(f"Duplicated observations in {label}")
    return xy.astype(int)


def _parts(artifact, spec):
    names = spec["target"]["nodes"]
    if not names or len(names) != len(set(names)):
        raise ValueError("Choose distinct node names for the measured feature")
    scene = artifact.scene
    unknown = set(names) - set(scene.graph.nodes_geometry)
    if unknown:
        raise ValueError(f"Selected nodes missing from artifact: {sorted(unknown)}")
    result = []
    for name in sorted(names):
        transform, key = scene.graph[name]
        m = scene.geometry[key].copy()
        m.apply_transform(transform)
        opening = any(fnmatchcase(name, expr) for expr in spec["aperture_node_globs"])
        result.append((name, m, opening))
    return result


def _declared_exposure(view, training, model_hash):
    photo = view["photo"]
    for key in ("session", "source_url", "author", "license"):
        if not isinstance(photo.get(key), str) or not photo[key].strip():
            raise ValueError("Missing photo identity field " + key)
    if view["role"] not in ("construction", "tuning", "heldout"):
        raise ValueError("Unknown photo role")
    if any(
        p["session"] == photo["session"] or p["sha256"] == photo["sha256"]
        for p in training
    ):
        return "fit_only"
    if view["role"] != "heldout":
        return "fit_only"
    first_target = _digest(view["blind_model_sha256"])
    if view["reservation"] == "exposed":
        return "independent_replay"
    if view["reservation"] != "reserved" or not view.get("preregistration"):
        raise ValueError(
            "A fresh holdout needs an explicit reservation and a pre-unblinding record"
        )
    if model_hash != first_target:
        raise ValueError("Reserved view is frozen for a different model")
    return "reserved"


def _exposures(views, training, model_hash, ledger):
    statuses = [_declared_exposure(v, training, model_hash) for v in views]
    if ledger is None:
        if "reserved" in statuses:
            raise ValueError("Fresh holdouts require a shared exposure_ledger path")
        return statuses
    if not views and not training:
        return statuses
    path = Path(ledger)
    path.parent.mkdir(parents=True, exist_ok=True)
    # One process gets the first read of a capture session, even if two jobs race.
    # Claim before measuring. An interrupted run can still replay its observations.
    with sqlite3.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS seen (identity TEXT PRIMARY KEY, model_sha256 TEXT NOT NULL)"
        )
        training_keys = {
            k
            for p in training
            for k in ("session:" + p["session"], "photo:" + p["sha256"])
        }
        db.executemany(
            "INSERT OR IGNORE INTO seen VALUES (?,?)",
            ((k, model_hash) for k in training_keys),
        )
        seen = {row[0] for row in db.execute("SELECT identity FROM seen")}
        keys = [
            ("session:" + v["photo"]["session"], "photo:" + v["photo"]["sha256"])
            for v in views
        ]
        for ids, status in zip(keys, statuses):
            if status != "reserved":
                seen.update(ids)
        for i, (ids, status) in enumerate(zip(keys, statuses)):
            if status == "reserved":
                statuses[i] = (
                    "independent_replay" if seen.intersection(ids) else "first_blind"
                )
            db.executemany(
                "INSERT OR IGNORE INTO seen VALUES (?,?)",
                ((key, model_hash) for key in ids),
            )
    return statuses


def _rasterize(mask, mesh, camera, intrinsic):
    import cv2

    xyz = (mesh.vertices - camera[:3, 3]) @ camera[:3, :3]
    triangles = xyz[mesh.faces]
    near = 0.01

    def draw(xyz):
        uv = xyz @ intrinsic.T
        xy = np.rint(uv[:, :2] / uv[:, 2:]).clip(-(2**25), 2**25).astype(np.int32)
        cv2.fillConvexPoly(mask, xy, 1)

    front = triangles[:, :, 2] >= near
    good = triangles[front.all(axis=1)]
    if len(good):
        h = good @ intrinsic.T
        screen = (
            np.rint(h[:, :, :2] / h[:, :, 2:]).clip(-(2**25), 2**25).astype(np.int32)
        )
        for pixels in screen:
            cv2.fillConvexPoly(mask, pixels, 1)
    for tri in triangles[front.any(axis=1) & ~front.all(axis=1)]:
        clipped = []
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            if a[2] >= near:
                clipped.append(a)
            if (a[2] >= near) != (b[2] >= near):
                clipped.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
        draw(np.asarray(clipped))


def _grade_view(parts, spec, view, exposure):
    data = _annotation(view)
    size = _finite(data["image_size_px"], (2,), "image size")
    if np.any(size < 1) or not np.equal(size, np.rint(size)).all():
        raise ValueError("Invalid image size")
    registration = view["camera"]
    k = _finite(registration["intrinsics_px"], (3, 3), "camera intrinsics")
    pose = _finite(registration["cv_camera_to_region_m"], (4, 4), "camera pose").copy()
    if (
        k[0, 0] <= 0
        or k[1, 1] <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1)
    ):
        raise ValueError("Invalid pinhole camera transform")
    origin = _finite(spec["target"]["origin_east_up_south_m"], (3,), "model origin")
    pose[:3, 3] -= origin
    groups = view["probe_groups"]
    if (
        not groups
        or any(g["expects"] not in ("opening", "solid") for g in groups)
        or len({g["id"] for g in groups}) != len(groups)
    ):
        raise ValueError("Declare distinct positive and/or negative probe groups")
    samples = [
        (g, xy) for g in groups for xy in _pixels(data[g["field"]], size, g["id"])
    ]
    pixels = np.array([p for _, p in samples])
    if len(np.unique(pixels, axis=0)) != len(pixels):
        raise ValueError("A photo pixel cannot count twice in one view")
    rays = np.linalg.solve(k, np.column_stack((pixels, np.ones(len(pixels)))).T).T
    directions = trimesh.unitize(rays @ pose[:3, :3].T)
    origins = np.tile(pose[:3, 3], (len(pixels), 1))
    depths = np.full(len(pixels), np.inf)
    first = [None] * len(pixels)
    kind = np.zeros(len(pixels), dtype=bool)
    silhouette = view.get("silhouette")
    if silhouette:
        import cv2

        skyline = _pixels(data[silhouette["field"]], size, "roofline")
        if len(set(skyline[:, 0])) != len(skyline):
            raise ValueError("Roofline columns must be distinct")
        mask = np.zeros((int(size[1]), int(size[0])), np.uint8)
    for node, mesh, opening in parts:
        points, indices, _ = mesh.ray.intersects_location(
            origins, directions, multiple_hits=False
        )
        for point, idx in zip(points, indices):
            depth = np.linalg.norm(point - origins[idx])
            if depth < depths[idx]:
                depths[idx] = depth
                first[idx] = node
                kind[idx] = opening
        if silhouette:
            _rasterize(mask, mesh, pose, k)
    counts = {g["id"]: {"matches": 0, "probes": 0} for g in groups}
    hits = []
    for i, (group, pixel) in enumerate(samples):
        match = first[i] is not None and (
            bool(kind[i]) == (group["expects"] == "opening")
        )
        counter = counts[group["id"]]
        counter["matches"] += int(match)
        counter["probes"] += 1
        hits.append(
            {
                "group": group["id"],
                "xy": pixel.tolist(),
                "node": first[i],
                "match": match,
                "distance_m": round(float(depths[i]), 5)
                if first[i] is not None
                else None,
            }
        )
    roof = None
    if silhouette:
        kw, kh = silhouette.get("opening_kernel_wh", [1, 1])
        if not isinstance(kh, int) or not isinstance(kw, int) or min(kw, kh) < 1:
            raise ValueError("Invalid silhouette kernel")
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((kh, kw), np.uint8))
        errors = []
        columns = []
        for x, y in skyline:
            rows = np.flatnonzero(mask[:, x])
            actual = int(rows[0]) if len(rows) else None
            columns.append([int(x), int(y), actual])
            if actual is not None:
                errors.append(abs(actual - int(y)))
        roof = {
            "samples": len(skyline),
            "hits": len(errors),
            "median_px": float(np.median(errors)) if errors else None,
            "p90_px": float(np.quantile(errors, 0.9)) if errors else None,
            "columns": [*columns],
        }
    return {
        "view_id": view["id"],
        "face": view["face"],
        "session": view["photo"]["session"],
        "exposure": exposure,
        "photo_sha256": view["photo"]["sha256"],
        "annotation_sha256": view["annotation"]["sha256"],
        "image_size_px": size.astype(int).tolist(),
        "control_p90_px": registration["control_p90_px"],
        "control_count": registration["control_count"],
        "groups": counts,
        "samples": hits,
        "roofline": roof,
    }


def _checks(grade, view):
    gate = view.get("thresholds")
    if gate is None:
        return {"status": "measured_without_thresholds", "checks": {}}
    checks = {}

    def bounded(value, low, high, label):
        if (
            not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError("Invalid gate value for " + label)
        return value

    def ratio(value, label):
        return bounded(value, 0, 1, label)

    def minimum(value, label):
        if not isinstance(value, int) or value < 1:
            raise ValueError("Expected a positive minimum for " + label)
        return value

    if not isinstance(gate["basis"], str) or not gate["basis"].strip():
        raise ValueError("Declare how thresholds were chosen")
    count = minimum(grade["control_count"], "registration controls")
    error = bounded(grade["control_p90_px"], 0, float("inf"), "camera reprojection")
    checks["camera"] = count >= minimum(
        gate["min_controls"], "min_controls"
    ) and error / grade["image_size_px"][0] <= ratio(
        gate["max_control_p90_fraction"], "registration"
    )
    if set(gate["groups"]) != set(grade["groups"]):
        raise ValueError("Provide thresholds for every scored probe group")
    for name, group in grade["groups"].items():
        rule = gate["groups"][name]
        checks[name] = group["probes"] >= minimum(rule["min_probes"], name) and group[
            "matches"
        ] / group["probes"] >= ratio(rule["min_match_fraction"], name)
    roof = grade["roofline"]
    if roof:
        rule = gate["roofline"]
        checks["roofline"] = (
            roof["samples"] >= minimum(rule["min_columns"], "roofline")
            and roof["hits"] / roof["samples"]
            >= ratio(rule["min_hit_fraction"], "roofline")
            and roof["p90_px"] is not None
            and roof["p90_px"] / grade["image_size_px"][0]
            <= ratio(rule["max_p90_fraction"], "roofline error")
        )
    return {
        "status": "pass" if all(checks.values()) else "below_threshold",
        "basis": gate["basis"],
        "checks": checks,
    }


def assess_facades(model, packet, *, exposure_ledger=None):
    """Measure a target building in its delivered scene. Unseen or reused views never clear a blind gate."""
    spec = load_facade_packet(packet)
    if spec.get("schema") != "worldblox.facades/1" or not spec.get("feature_id"):
        raise ValueError("Invalid facade work packet")
    faces = spec["faces"]
    if (
        not faces
        or len(faces) != len(set(faces))
        or not all(isinstance(f, str) and f for f in faces)
    ):
        raise ValueError("List the unique expected exterior face identifiers")
    artifact = model if isinstance(model, FacadeArtifact) else FacadeArtifact(model)
    if artifact.sha256 != _digest(spec["target"]["sha256"]):
        raise ValueError(
            "Facade evaluation target hash differs from delivered GLB; explicitly bind and remeasure the new artifact"
        )
    views = spec["views"]
    if len({v["id"] for v in views}) != len(views) or any(
        v["face"] not in faces for v in views
    ):
        raise ValueError("Invalid view or face identifier")
    # Include tuning roles from the view manifest as well as separately catalogued construction inputs.
    training = list(spec["construction_photos"]) + [
        v["photo"] for v in views if v["role"] in ("construction", "tuning")
    ]
    for row in training:
        _digest(row["sha256"])
        if not row.get("session"):
            raise ValueError("Construction views require capture-session IDs")
    parts = _parts(artifact, spec) if views else []
    grades = []
    exposures = _exposures(views, training, artifact.sha256, exposure_ledger)
    for view, exposure in zip(views, exposures):
        grade = _grade_view(parts, spec, view, exposure)
        grade["gate"] = _checks(grade, view)
        grades.append(grade)
    by_face = {}
    for face in faces:
        subset = [g for g in grades if g["face"] == face]
        exposures = Counter(g["exposure"] for g in subset)
        status = (
            "first_blind"
            if exposures["first_blind"]
            else "independent_replay"
            if exposures["independent_replay"]
            else "fit_only"
            if subset
            else "unobserved"
        )
        # An improvement in one metric never certifies unrelated details, other elevations or unseen areas.
        blind = [g for g in subset if g["exposure"] == "first_blind"]
        passed = bool(blind) and all(g["gate"]["status"] == "pass" for g in blind)
        by_face[face] = {
            "status": status,
            "views": [g["view_id"] for g in subset],
            "independent_sessions": sorted(
                {g["session"] for g in subset if g["exposure"] != "fit_only"}
            ),
            "blind_sample_gate_passed": passed,
        }
    return {
        "feature_id": spec["feature_id"],
        "model_sha256": artifact.sha256,
        "selected_nodes": len(parts),
        "faces": by_face,
        "views": grades,
        "faces_with_independent_measurements": sum(
            bool(f["independent_sessions"]) for f in by_face.values()
        ),
        "all_faces_pass_blind_sample_gates": all(
            f["blind_sample_gate_passed"] for f in by_face.values()
        ),
        "scope": "Building-only rays on visible annotated pixels and optional skyline columns. Use externally visible, unoccluded points. Counts do not certify whole walls or unseen details.",
    }
