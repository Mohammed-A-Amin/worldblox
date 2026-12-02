"""Predict normalized opening boxes on an unseen rectified wall using only its aspect ratio."""

import hashlib
import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("build/facade-selection/CMP_facade_DB_base.zip")


def read_examples(archive):
    for name in sorted(archive.namelist()):
        if not name.endswith(".xml"):
            continue
        with Image.open(io.BytesIO(archive.read(name[:-4] + ".jpg"))) as im:
            aspect = im.width / im.height
        root = ET.fromstring(b"<annotations>" + archive.read(name) + b"</annotations>")
        boxes = []
        for obj in root.findall("object"):
            if obj.findtext("labelname", "").strip() == "window":
                u, v = [[float(p.text) for p in obj.findall("./points/" + axis)] for axis in ("y", "x")]
                boxes.append([min(u), min(v), max(u), max(v)])
        yield name, aspect, np.asarray(boxes).reshape(-1, 4)


def hits(predicted, actual):
    if not len(predicted) or not len(actual):
        return 0
    a, b = predicted[:, None], actual[None, :]
    intersection = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(axis=2)
    union = (a[..., 2:] - a[..., :2]).prod(axis=2) + (b[..., 2:] - b[..., :2]).prod(axis=2) - intersection
    edges = csr_matrix((intersection > 0) & (intersection >= 0.5 * union))
    return int((maximum_bipartite_matching(edges, perm_type="column") >= 0).sum())


def grid(rows, columns, fill):
    return np.array([[(x + 0.5 - fill / 2) / columns, (y + 0.5 - fill / 2) / rows,
                      (x + 0.5 + fill / 2) / columns, (y + 0.5 + fill / 2) / rows]
                     for x in range(columns) for y in range(rows)])


def grade(examples, predict):
    correct = total = proposed = 0
    for _, aspect, actual in examples:
        prediction = predict(aspect)
        correct += hits(prediction, actual)
        proposed += len(prediction)
        total += len(actual)
    return dict(matches=correct, proposed=proposed, annotated=total, f1=2 * correct / (proposed + total))


def main():
    with ZipFile(ARCHIVE) as archive:
        examples = list(read_examples(archive))
    train, test = [], []
    for example in examples:
        bucket = int.from_bytes(hashlib.sha256(example[0].encode()).digest()[:4], "big") % 4
        (test if bucket == 0 else train).append(example)
    def predict_grid(aspect, params):
        rows, spacing, fill = params
        return grid(rows, max(1, round(rows * aspect / spacing)), fill)
    candidates = [(r, s, f) for r in (2, 3, 4, 5) for s in (0.7, 1, 1.4) for f in (0.45, 0.65)]
    subset = train[::4]
    best = max(candidates, key=lambda p: grade(subset, lambda a: predict_grid(a, p))["f1"])
    def exemplar(aspect):
        return min(train, key=lambda entry: abs(np.log(aspect / entry[1])))[2]
    report = dict(train=len(train), calibration=len(subset), held_out=len(test), grid_parameters=best,
                  training_archive_sha256=hashlib.file_digest(ARCHIVE.open("rb"), "sha256").hexdigest(),
                  fixed_grid=grade(test, lambda a: predict_grid(a, (3, 1, 0.65))),
                  calibrated_grid=grade(test, lambda a: predict_grid(a, best)), nearest_layout=grade(test, exemplar))
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
