"""Choose one opening review request using only source pixels and detector proposals."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

HERE = Path(__file__).resolve().parent
BUILD = Path("build/third-building")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = w * h
    return area / max(
        1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    )


def nms(rows, threshold):
    result = []
    for row in sorted(rows, key=lambda r: (-r["score"], r["panel"], r["box"])):
        if not any(
            row["panel"] == o["panel"]
            and row["class"] == o["class"]
            and iou(row["box"], o["box"]) >= threshold
            for o in result
        ):
            result.append(row)
    return result


def baselines(network, regions):
    out = []
    for n in network["predictions"]:
        labels = [c for c in ["door", "window"] if c in n["label"].lower()]
        x, y, r, b = n["box"]
        a, d, e, f = regions[n["panel"]]
        cx = (x + r) / 2
        cy = (y + b) / 2
        if len(labels) == 1 and min(r - x, b - y) >= 12 and a < cx < e and d < cy < f:
            out.append({**n, "class": labels[0]})
    return nms(out, 0.5)


def matches(image, regions, seed):
    x, y, r, b = map(round, seed["box"])
    template = image[y:b, x:r]
    w0 = r - x
    h0 = b - y
    out = []
    for panel, (x1, y1, x2, y2) in regions.items():
        search = image[y1:y2, x1:x2]
        for scale in [0.8, 1.0, 1.2]:
            w, h = round(w0 * scale), round(h0 * scale)
            if min(w, h) < 3 or h > search.shape[0] or w > search.shape[1]:
                continue
            thumb = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
            for flipped in [False, True]:
                map_ = cv2.matchTemplate(
                    search,
                    cv2.flip(thumb, 1) if flipped else thumb,
                    cv2.TM_CCOEFF_NORMED,
                )
                # Isolate peak center candidates, then suppress overlapping sightings across scales/orientations.
                mx = maximum_filter(map_, size=(max(3, h // 3), max(3, w // 3)))
                for j, i in np.argwhere((map_ >= 0.60) & (map_ == mx)):
                    out.append(
                        {
                            "panel": panel,
                            "class": seed["class"],
                            "box": [
                                float(x1 + i),
                                float(y1 + j),
                                float(x1 + i + w),
                                float(y1 + j + h),
                            ],
                            "score": float(map_[j, i]),
                            "scale": scale,
                            "flipped": flipped,
                        }
                    )
    return nms(out, 0.3)


def surrounds(box, im):
    x, y, r, b = box
    pad = max(18, round(max(r - x, b - y) * 0.32))
    return [
        max(0, int(x) - pad),
        max(0, int(y) - pad),
        min(im.width, int(np.ceil(r)) + pad),
        min(im.height, int(np.ceil(b)) + pad),
    ]


def select():
    cfg = json.loads((HERE / "panels.json").read_bytes())
    regions = cfg["regions"]
    n = json.loads((BUILD / "network.json").read_bytes())
    assert digest(BUILD / "drawing.png") == n["image_sha256"]
    im = Image.open(BUILD / "drawing.png").convert("RGB")
    grey = np.asarray(im.convert("L"))
    zeros = baselines(n, regions)
    ranking = []
    for idx, row in enumerate(zeros):
        x, y, r, b = row["box"]
        x1, y1, x2, y2 = regions[row["panel"]]
        if (
            x <= x1 + 1
            or y <= y1 + 1
            or r >= x2 - 1
            or b >= y2 - 1
            or r - x > 0.4 * (x2 - x1)
            or b - y > 0.4 * (y2 - y1)
        ):
            continue
        family = matches(grey, regions, row)
        members = [
            m
            for m in family
            if m["panel"] != row["panel"] or iou(row["box"], m["box"]) < 0.3
        ]
        extra = [
            m
            for m in members
            if not any(
                m["panel"] == p["panel"] and iou(m["box"], p["box"]) >= 0.3
                for p in zeros
            )
        ]
        ranking.append(
            {
                "id": idx,
                "uncovered": len(extra),
                "repeat_count": len(members),
                "confidence": row["score"],
                "uncovered_boxes": extra,
            }
        )
    ranking.sort(
        key=lambda k: (-k["uncovered"], -k["repeat_count"], -k["confidence"], k["id"])
    )
    selected = ranking[0]["id"] if ranking else None
    crop = None
    if selected is not None:
        box = surrounds(zeros[selected]["box"], im)
        crop = im.crop(box)
        crop.save(BUILD / "review.png")
        crop = {"bounds": box, "png_sha256": digest(BUILD / "review.png")}
    return {
        "algorithm_sha256": digest(Path(__file__)),
        "network_sha256": digest(BUILD / "network.json"),
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "sheet_sha256": digest(
            Path(".cache/measured-elevations/wiener-elevations.tif")
        ),
        "normalized_image_sha256": n["image_sha256"],
        "panels_sha256": digest(HERE / "panels.json"),
        "zero": zeros,
        "ranking": ranking,
        "selected": selected,
        "crop": crop,
    }


if __name__ == "__main__":
    out = select()
    (HERE / "frozen-request.json").write_text(
        json.dumps(out, sort_keys=True, indent=2) + "\n"
    )
    print(len(out["zero"]), len(out["ranking"]), out["selected"], out["crop"])
    print(
        [
            {k: v for k, v in r.items() if k != "uncovered_boxes"}
            for r in out["ranking"][:4]
        ]
    )
