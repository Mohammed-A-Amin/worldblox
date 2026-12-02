"""Probe withheld pixels for directly triangulated candidates; keep GPS-derived plan positions diagnostic."""

import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap as cm
from PIL import Image

from metadata import HERE, OUT
from shortlist import WOUT
from track_audit import similarity, plan_basis


def peak(source, uv, target, uv_pred):
    u, v = np.rint(uv).astype(int)
    a, b = np.rint(uv_pred).astype(int)
    h, w = target.shape
    if (
        a < 16
        or b < 16
        or a + 16 >= w
        or b + 16 >= h
        or u < 8
        or v < 8
        or u + 8 >= w
        or v + 8 >= h
    ):
        return None
    tpl = source[v - 7 : v + 8, u - 7 : u + 8]
    area = target[b - 15 : b + 16, a - 15 : a + 16]
    response = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
    j, i = np.unravel_index(np.argmax(response), response.shape)
    yy, xx = np.indices(response.shape)
    score = float(response[j, i])
    gap = score - float(response[(yy - j) ** 2 + (xx - i) ** 2 >= 16].max())
    pos = np.array([a + i - 8, b + j - 8])
    return {
        "xy": pos.tolist(),
        "cc": score,
        "gap": gap,
        "dist_px": float(np.linalg.norm(pos - uv_pred)),
    }


def main():
    model = cm.Reconstruction(OUT / "colmap-drive-calibration/global/0")
    ims = {
        Path(model.image(i).name).stem: model.image(i) for i in model.reg_image_ids()
    }
    grays = {}
    for k in ims:
        im = Image.open(OUT / "street" / (k + ".jpg")).convert("L")
        im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        grays[k] = np.array(im)
    masks = (
        json.loads((HERE / "photo-audit.json").read_bytes())["street_masks"]
        + json.loads((HERE / "bridge-mask.json").read_bytes())["polygons"]
    )
    rows = []
    for name in ("street", "bridge"):
        rows += json.loads((HERE / (name + "-observations.json")).read_bytes())
    visibility = {
        r["id"]: [np.array(p, np.float32) for p in m]
        for r, m in zip(rows, masks, strict=True)
    }
    candidates = json.loads((HERE / "direct-triangulation.json").read_bytes())[
        "candidates"
    ]
    options = json.loads((HERE / "anchored-shortlist.json").read_bytes())["target"]
    edge = json.loads((WOUT / "edges.json").read_bytes())["features"][options["wall"]]
    centers, gps, horizontal, _, _ = plan_basis(list(ims.values()))
    out = []
    for i, c in enumerate(candidates):
        if not c.get("passed_two_view_numeric"):
            continue
        xyz = np.array(c["xyz_relative"])
        q = similarity(centers @ horizontal, gps, (xyz @ horizontal)[None, :])[0] * [
            1,
            -1,
        ]
        delta = q - np.array(edge["start"])
        tests = []
        for key, im in ims.items():
            if key in c["views"]:
                continue
            local = im.cam_from_world() * xyz
            if local[2] <= 0:
                continue
            full = im.camera.img_from_cam(local)
            target = full * 1600 / 3072
            display = full * np.array([1000 / 3072, 563 / 1728])
            inside = any(
                cv2.pointPolygonTest(p, tuple(display), False) >= 0
                for p in visibility[key]
            )
            if not inside:
                continue
            pe = [
                peak(grays[n], np.asarray(o) * 1600 / 3072, grays[key], target)
                for n, o in zip(c["views"], c["pixel_observations"], strict=True)
            ]
            ok = all(
                t and t["cc"] >= 0.8 and t["gap"] >= 0.05 and t["dist_px"] <= 3
                for t in pe
            )
            ok = bool(ok and np.linalg.norm(np.array(pe[0]["xy"]) - pe[1]["xy"]) <= 3)
            tests.append(
                {
                    "extra_view": key,
                    "projected_xy": target.tolist(),
                    "two_sources": pe,
                    "passed": ok,
                }
            )
        out.append(
            {
                "candidate": i,
                "same_tie_third_view_observations": tests,
                "provisional_plan_mapped_along_normal_m": [
                    float(delta @ np.asarray(edge[k])) for k in ("axis", "outward")
                ],
            }
        )
    report = {
        "tested": out,
        "grade": "Absolute error cannot be computed from assumed level + camera-up alignment, GPS only and unlocated facade fragments. A successful texture match validates relative pixel prediction and can be shared across duplicate surfaces.",
    }
    (HERE / "third-view.json").write_text(
        json.dumps(report, sort_keys=True, indent=1) + "\n"
    )
    print(
        len(out),
        sum(len(r["same_tie_third_view_observations"]) for r in out),
        sum(
            any(x["passed"] for x in r["same_tie_third_view_observations"]) for r in out
        ),
        np.quantile(
            [r["provisional_plan_mapped_along_normal_m"] for r in out],
            [0, 0.5, 1],
            axis=0,
        ),
    )


if __name__ == "__main__":
    main()
