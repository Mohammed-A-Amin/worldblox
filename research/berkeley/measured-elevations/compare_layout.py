"""Compare the pre-existing image detector and drawing-specific proposals; emit and check the automated Greek façade."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from score_layout import HERE, overlap, score
from stage import OPENINGS, SCALE, build, metric, photo_grade
from verify import covered

from worldblox.export import write_json


def prune(data, panel):
    x, y, r, b = panel
    chosen = []
    for row in sorted(data, key=lambda r: -r["score"]):
        tag = row["label"]
        q = np.array(row["box"])
        cx = (q[0] + q[2]) / 2
        if (
            "door" in tag
            and "window" not in tag
            and x <= cx <= r
            and abs(q[3] - b) <= 0.15 * (b - y)
            and all(overlap(q, b) <= 0.5 for b in chosen)
        ):
            chosen.append(q)
    return [a.tolist() for a in chosen]


def automatic_mesh(rows, base, out):
    T = np.array(base["asset"]["local_to_world_m"])
    pts = np.array(rows[0]["predictions"])
    original = np.array(OPENINGS)
    assert len(pts) == len(original) == 3
    sources = {
        **base["sources"],
        "automatic_openings": {
            "source": "Frozen raster detector F26 on the stage drawing. Other wall/column placements and source frame remain F25 manual.",
            "sha256": hashlib.sha256(
                (HERE / "drawing_openings.py").read_bytes()
            ).hexdigest(),
        },
    }
    out.mkdir(exist_ok=True, parents=True)
    asset = build(
        T[1, 3], T[[0, 2], 3], T[[0, 2], 0], T[[0, 2], 2], out, sources, rectangles=pts
    )
    scene = trimesh.load(out / "greek-stage-local.glb", force="scene", process=False)
    mesh = trimesh.util.concatenate(list(scene.geometry.values()))
    checks = []
    for l, t, r, b in pts:
        m = metric((l + r) / 2, (t + b) / 2)
        mid = covered(mesh, *m)
        sides = [covered(mesh, *metric(x, (t + b) / 2)) for x in (l - 4, r + 4)]
        assert not mid and all(sides)
        checks.append({"center_clear": not mid, "adjacent_solids": sum(sides)})
    info = {
        "asset": asset,
        "actual_mesh_tests": checks,
        "per_opening_signed_width_difference_m": (
            (pts[:, 2] - pts[:, 0]) - (original[:, 2] - original[:, 0])
        )
        * SCALE,
        "per_opening_signed_height_difference_m": (original[:, 1] - pts[:, 1]) * SCALE,
        "heldout_photo_iou_automated": [x["iou"] for x in photo_grade(pts)["openings"]],
        "heldout_photo_iou_manual": [x["iou"] for x in base["photo_check"]["openings"]],
        "registered_source_mesh": str(out / "greek-stage-registered.glb"),
    }
    info = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in info.items()}
    write_json(
        out / "greek-stage-registered.json",
        {**info, "sources": sources, "local_to_world_m": T.tolist()},
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vision_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    vs = json.loads(args.vision_run.read_bytes())
    rows = json.loads((HERE / "layout-results.json").read_bytes())["cases"]
    data = []
    for c in rows:
        row = {"sheet_panel": c["id"]}
        for k, ds in [
            ("whole_sheet", vs["full"][c["input"]]),
            ("single_panel", vs["panels"][c["id"]]),
        ]:
            boxes = prune(ds, c["panel"])
            mat, scores = score(boxes, c["truth"])
            row[k] = {"door_boxes": boxes, "all_iou": mat.tolist(), "scores": scores}
        data.append(row)
        print(
            c["id"],
            [
                (
                    r,
                    row[r]["scores"][0]["matched"],
                    row[r]["scores"][0]["missed"],
                    row[r]["scores"][0]["false_positive"],
                )
                for r in ("whole_sheet", "single_panel")
            ],
        )
    res = {
        "model": {k: v for k, v in vs.items() if k not in ("full", "panels")},
        "raw_detections": {"full": vs["full"], "panels": vs["panels"]},
        "scored": data,
        "automatic_mesh": automatic_mesh(
            rows, json.loads((HERE / "results.json").read_bytes()), args.output
        ),
    }
    write_json(HERE / "layout-vision-results.json", res)
