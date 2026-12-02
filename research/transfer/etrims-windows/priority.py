"""Estimate three-crop scheduling benefit with frozen development and cross-dataset tests."""

import argparse
import io
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from grade import ARC, HERE, SHA, labels, measure, metrics, suppress
from PIL import Image

from worldblox.export import write_json
from worldblox.window_priority import FEATURES, crop_benefits, crop_features

CMP = Path("build/facade-selection/CMP_facade_DB_base.zip")
OUT = Path("build/etrims-windows")


def fit(x, y):
    mu = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1
    z = (x - mu) / scale
    coef = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return {
        "features": FEATURES,
        "mean": mu.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "offset": float(y.mean()),
        "ridge_penalty": 10,
    }


def cmp_labels(z, name):
    # The providers store vertical normalized coordinates in x, and horizontal in y.
    mask = np.array(Image.open(io.BytesIO(z.read(name[:-4] + ".png"))))
    h, w = mask.shape
    xml = ET.fromstring(
        b"<annotations>" + z.read(name[:-4] + ".xml") + b"</annotations>"
    )
    boxes = []
    for obj in xml.findall("object"):
        if obj.findtext("labelname", "").strip() == "window":
            x = np.array([float(v.text) for v in obj.findall("./points/y")]) * w
            y = np.array([float(v.text) for v in obj.findall("./points/x")]) * h
            boxes.append([x.min(), y.min(), x.max(), y.max()])
    if (mask == 3).any():
        cover = np.zeros_like(mask, dtype=bool)
        for x, y, X, Y in boxes:
            cover[
                max(0, int(np.floor(y)) - 1) : min(h, int(np.ceil(Y)) + 1),
                max(0, int(np.floor(x)) - 1) : min(w, int(np.ceil(X)) + 1),
            ] = True
        agreement = float(cover[mask == 3].mean())
        if agreement < 0.98:
            raise ValueError(f"CMP annotation alignment {name} {agreement}")
    return mask == 3, boxes


def evaluate_source(which):
    external = which == "cmp"
    archive = CMP if external else ARC
    split = json.loads((HERE / "cmp-split.json").read_bytes())
    if sha256(archive.read_bytes()).hexdigest() != (
        split["archive_sha256"] if external else SHA
    ):
        raise ValueError("Source archive changed")
    corpus = OUT / ("cmp-predictions" if external else "predictions")
    output = []
    with ZipFile(archive) as z:
        members = (
            split["members"]
            if external
            else sorted(
                n for n in z.namelist() if "/images/08_" in n and n.endswith(".jpg")
            )
        )
        for n in members:
            key = Path(n).stem
            raw = z.read(n)
            source = json.loads((corpus / (key + ".json")).read_bytes())
            if sha256(raw).hexdigest() != source["key"]["image_sha256"]:
                raise ValueError("Changed image")
            features = crop_features(
                Image.open(io.BytesIO(raw)),
                suppress(source["scans"][0]),
                source["size"],
            )
            truth, boxes = cmp_labels(z, n) if external else labels(z, key)
            scans = source["scans"]
            measurements = []
            for omit in (-2, -1, 0, 1, 2, 3):
                # -2 is full-frame only. -1 adds all 4 crops; other indices skip one.
                indices = (
                    [0] if omit == -2 else [0] + [i + 1 for i in range(4) if i != omit]
                )
                rows = suppress([row for i in indices for row in scans[i]])
                rec = measure(rows, truth, boxes, source["size"])
                rec.update(
                    calls=len(indices),
                    seconds=sum(source["elapsed_seconds"][i] for i in indices),
                )
                measurements.append(rec)
            output.append(
                {
                    "id": key,
                    "features": features,
                    "scores": measurements,
                    "refs": len(boxes),
                }
            )
    return output


def labels_for(rows):
    xs = []
    ys = []
    for r in rows:
        all_passes = r["scores"][1]
        xs.extend(r["features"])
        ys.extend(
            [
                (all_passes["tp"] - v["tp"]) - 0.25 * (all_passes["fp"] - v["fp"])
                for v in r["scores"][2:]
            ]
        )
    return np.array(xs), np.array(ys)


def grade(rows, models):
    cases = []
    total = defaultdict(Counter)
    for row in rows:
        key = row["id"]
        feats = row["features"]
        scores = row["scores"]
        loss = np.array([s["tp"] - 0.25 * s["fp"] for s in scores[2:]])
        index = {
            "full": 0,
            "all": 1,
            "hash": 2
            + int(sha256(("worldblox-drop-one:" + key).encode()).hexdigest(), 16) % 4,
            "anchors": 2 + int(feats[:, 2].argmin()),
            "learned": 2 + int(crop_benefits(feats, models[key]).argmin()),
            "answer_key": 2 + int(loss.argmax()),
        }
        for k, i in index.items():
            total[k].update(scores[i])
        cases.append(
            {
                "id": key,
                "refs": row["refs"],
                "drop_by_rule": {k: i - 2 for k, i in index.items() if i >= 2},
                "crop_benefit_estimate": crop_benefits(feats, models[key]).tolist(),
                "per_selection_scores": scores,
            }
        )
    return {"methods": {m: metrics(t) for m, t in total.items()}, "images": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "transfer"))
    args = parser.parse_args()
    if args.stage == "fit":
        rows = evaluate_source("etrims")
        groups = {row["id"].split("_")[0] for row in rows}
        cross = {}
        for group in groups:
            others = [r for r in rows if r["id"].split("_")[0] != group]
            shared = fit(*labels_for(others))
            cross.update(
                {r["id"]: shared for r in rows if r["id"].split("_")[0] == group}
            )
        write_json(HERE / "priority-development.json", grade(rows, cross))
        write_json(HERE / "priority-model.json", fit(*labels_for(rows)))
    else:
        file = HERE / "priority-model.json"
        learned = json.loads(file.read_bytes())
        rows = evaluate_source("cmp")
        result = grade(rows, {r["id"]: learned for r in rows})
        result["model_sha256"] = sha256(file.read_bytes()).hexdigest()
        write_json(HERE / "priority-transfer.json", result)
