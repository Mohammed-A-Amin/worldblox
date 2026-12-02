"""Score frozen image-only proposals against Bonn's separate semantic and instance masks."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from worldblox.export import write_json

HERE = Path(__file__).resolve().parent
ARC = Path(".cache/etrims/source.zip")
SOURCE = "https://www.ipb.uni-bonn.de/projects/etrims_db/downloads/etrims-db_v1.zip"
SHA = "cc69aa500375e2add7f19c3490be4bf8838eef25f201b4e673c63837e0785ddf"
METHODS = (
    "full",
    "all",
    "all_confirmed",
    "selective",
    "selective_confirmed",
    "hash",
    "hash_confirmed",
)


def matrix(a, b):
    a = np.asarray(a).reshape(-1, 4)
    b = np.asarray(b).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(hi - lo, 0), axis=2)
    left = np.prod(a[:, 2:] - a[:, :2], axis=1)
    right = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / np.maximum(left[:, None] + right[None, :] - inter, 1e-12)


def suppress(scans, locked=()):
    ordered = sorted(scans, key=lambda r: (-r["score"], r["crop"], r["box"]))
    keep = list(locked)
    for row in ordered:
        if not keep or matrix([row["box"]], [r["box"] for r in keep]).max() <= 0.5:
            keep.append(row)
    return keep


def needs_crops(source):
    full = suppress(source["scans"][0])
    heights = [
        (r["box"][3] - r["box"][1]) / source["size"][1]
        for r in full
        if r["score"] >= 0.35
    ]
    return len(heights) < 2 or np.quantile(heights, 0.25) < 0.12


def proposals(source, method, escalate):
    scans = source["scans"]
    full = suppress(scans[0])
    if not escalate:
        return full
    if not method.endswith("_confirmed"):
        return suppress([r for s in scans for r in s])
    others = [r for s in scans[1:] for r in s]
    confirmed = []
    for r in others:
        peers = [p["box"] for s in scans for p in s if p["crop"] != r["crop"]]
        if r["score"] >= 0.45 or (peers and matrix([r["box"]], peers).max() >= 0.4):
            confirmed.append(r)
    return suppress(confirmed, full)


def labels(z, key):
    def mask(kind):
        with z.open(f"etrims-db_v1/{kind}/08_etrims-ds/{key}.png") as f:
            return np.array(Image.open(f))

    semantic = mask("annotations") == 8
    obj = mask("annotations-object")
    ids = np.unique(obj[semantic])
    if 0 in ids:
        raise ValueError("Zero instance identifier on a window")
    boxes = []
    for i in ids:
        y, x = np.nonzero((obj == i) & semantic)
        boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
    return semantic, boxes


def measure(rows, truth, boxes, size):
    h, w = truth.shape
    scale = np.array([w / size[0], h / size[1]] * 2)
    pred = np.asarray([r["box"] for r in rows], dtype=float).reshape(-1, 4) * scale
    iou = matrix(pred, boxes)
    # Favor any additional above-threshold match over improving an existing match.
    ridx, cidx = linear_sum_assignment(-(iou + (iou >= 0.5) * (1 + min(iou.shape))))
    tp = int((iou[ridx, cidx] >= 0.5).sum())
    pixels = np.zeros_like(truth)
    for x0, y0, x1, y1 in pred:
        pixels[
            max(0, int(np.floor(y0))) : min(h, int(np.ceil(y1))),
            max(0, int(np.floor(x0))) : min(w, int(np.ceil(x1))),
        ] = True
    return {
        "tp": tp,
        "fp": len(rows) - tp,
        "fn": len(boxes) - tp,
        "intersection": int((pixels & truth).sum()),
        "union": int((pixels | truth).sum()),
    }


def metrics(total):
    d = dict(total)
    d["precision"] = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else None
    d["recall"] = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else None
    d["pixel_iou"] = d["intersection"] / d["union"] if d["union"] else None
    return d


def main():
    if sha256(ARC.read_bytes()).hexdigest() != SHA:
        raise ValueError("Changed archive")
    files = sorted(Path("build/etrims-windows/predictions").glob("*.json"))
    if len(files) != 60:
        raise ValueError("One prediction file per release scene required")
    source = {p.stem: json.loads(p.read_bytes()) for p in files}
    selected = {k for k, v in source.items() if needs_crops(v)}
    order = sorted(
        source, key=lambda k: sha256(("worldblox-etrims-v1:" + k).encode()).digest()
    )
    matched_cost = set(order[: len(selected)])
    cases = []
    sums = defaultdict(lambda: defaultdict(Counter))
    refs_total = 0
    with ZipFile(ARC) as z:
        for key, v in source.items():
            truth, boxes = labels(z, key)
            if (
                sha256(
                    z.read(f"etrims-db_v1/images/08_etrims-ds/{key}.jpg")
                ).hexdigest()
                != v["key"]["image_sha256"]
            ):
                raise ValueError("Image differs from prediction source")
            refs_total += len(boxes)
            row = {
                "id": key,
                "refs": len(boxes),
                "selective_crops": key in selected,
                "hash_crops": key in matched_cost,
                "methods": {},
            }
            for method in METHODS:
                extra = (
                    method.startswith("all")
                    or (method.startswith("selective") and key in selected)
                    or (method.startswith("hash") and key in matched_cost)
                )
                rec = measure(proposals(v, method, extra), truth, boxes, v["size"])
                rec.update(
                    calls=5 if extra else 1,
                    seconds=sum(v["elapsed_seconds"][: 5 if extra else 1]),
                )
                row["methods"][method] = rec
                for group in ("all", key.split("_")[0]):
                    sums[group][method].update(rec)
            cases.append(row)
    result = {
        "archive": SOURCE,
        "sha256": SHA,
        "images": len(source),
        "count_from_instance_masks": refs_total,
        "paper_table_2_windows": 1016,
        "methods": {g: {m: metrics(t) for m, t in a.items()} for g, a in sums.items()},
        "cases": cases,
        "notes": "Window class 8 and positive source instance IDs. Bounds cover annotated visible pieces. Rectangle IoU and pixel-union IoU measure two distinct properties. Inference timing sums the relevant recorded forward passes and includes per-pass preprocessing in this CPU run; it excludes model load and grading.",
    }
    write_json(HERE / "results.json", result)
    for m, r in result["methods"]["all"].items():
        print(
            m,
            r["calls"],
            r["tp"],
            r["fp"],
            r["fn"],
            round(r["precision"], 3),
            round(r["recall"], 3),
            round(r["pixel_iou"], 3),
        )
    print("Source objects", refs_total, "published 1016")


if __name__ == "__main__":
    main()
