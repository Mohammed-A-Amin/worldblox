"""One-to-one held-back image grades with explicit out-of-scope and partial opening handling."""

import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon, box

from geometry import bounds, images, model, project, similarity
from views import AUDIT, read, write


def grade(im, label, rows, arm):
    full = []
    excluded = []
    roi = Polygon(label["roi"]) if label["roi"] else None
    frame = box(0, 0, 1000, 665)
    for r in rows:
        if arm not in r:
            continue
        q = np.array(r[arm])
        t = np.linspace(0, 1, 17)[:, None]
        curve = np.concatenate(
            [(1 - t) * a + t * b for a, b in zip(q, np.roll(q, -1, 0))]
        )
        u, z = project(im, curve)
        if (z <= 0).any() or not np.isfinite(u).all():
            excluded.append([r["id"], "behind_camera_or_unprojectable"])
            continue
        b = bounds(u)
        shape = box(*b).intersection(frame)
        if shape.is_empty or shape.area < 1:
            excluded.append([r["id"], "off_sensor"])
            continue
        if roi is None:
            # No portico exists in the frame. In-frame geometry would be a false projection.
            full.append((r, tuple(shape.bounds), project(im, q)[0]))
            continue
        pbox = np.array(shape.bounds)
        if any(
            r["kind"] == p["kind"]
            and box(*p["visible_box"]).intersection(shape).area / max(1, shape.area)
            > 0.35
            for p in label["partial"]
        ):
            excluded.append([r["id"], "partly_visible_reference"])
            continue
        if roi.intersection(shape).area / shape.area < 0.5:
            excluded.append([r["id"], "outside_labeled_face"])
            continue
        full.append((r, pbox, project(im, q)[0]))
    labs = label["objects"]
    ious = np.zeros((len(full), len(labs)))
    for i, (r, b, _) in enumerate(full):
        for j, lab in enumerate(labs):
            if r["kind"] == lab["kind"]:
                ious[i, j] = similarity(np.array(b), np.array(lab["box"]))
    matches = []
    for i, j in zip(*linear_sum_assignment(-ious)):
        if ious[i, j] < 0.5:
            continue
        r, b, c = full[i]
        lab = labs[j]
        b = np.array(b)
        lb = np.array(lab["box"])
        m = {
            "source": r["id"],
            "label": lab["id"],
            "iou": float(ious[i, j]),
            "kind": r["kind"],
            "center_error_px": float(
                np.linalg.norm((b[:2] + b[2:] - lb[:2] - lb[2:]) / 2)
            ),
        }
        if "corners" in lab:
            l = np.array(lab["corners"])
            m["mean_corner_error_px"] = min(
                float(
                    np.linalg.norm(
                        np.roll(c[::-1] if flip else c, k, axis=0) - l, axis=1
                    ).mean()
                )
                for flip in (True, False)
                for k in range(4)
            )
        matches.append(m)
    return {
        "labels": len(labs),
        "label_classes": [l["kind"] for l in labs],
        "scored_proposals": len(full),
        "matches": matches,
        "scored": [
            {
                "id": r["id"],
                "box": list(b),
                "best_iou": float(ious[i].max()) if labs else 0,
            }
            for i, (r, b, c) in enumerate(full)
        ],
        "exclusions": excluded,
    }


def main():
    additional = read("extra-camera.json")["index"]
    labels = {**read("audit-labels.json"), **read("extra-labels.json")}
    cams = images(model(), [*AUDIT, additional])
    data = {}
    expansion = "--union" in sys.argv
    if expansion:
        extra = read("union-camera.json")["index"]
        labels.update(read("union-labels.json"))
        cams = images(model(), [*AUDIT, additional, extra])
    for tag in ("paired-", "union-") if expansion else ("", "context-", "augmented-"):
        try:
            rows = read(tag + "geometry.json")["rows"]
        except FileNotFoundError:
            continue
        for arm in ("single", "multi"):
            results = {
                i: grade(cam, labels[str(i)], rows, arm) for i, cam in cams.items()
            }
            counts = {
                key: sum(r[key] for r in results.values())
                for key in ("labels", "scored_proposals")
            }
            hits = sum(len(r["matches"]) for r in results.values())
            data[tag + arm] = {
                "per_view": results,
                "counts": {**counts, "hits": hits},
                "precision": hits / counts["scored_proposals"]
                if counts["scored_proposals"]
                else None,
                "recall": hits / counts["labels"],
            }
    write("union-evaluation.json" if expansion else "evaluation.json", data)
    print([(k, v["counts"]) for k, v in data.items()])


if __name__ == "__main__":
    main()
