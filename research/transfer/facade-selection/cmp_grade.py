"""Check frozen single-view window boxes against published object instances and actual facade materials."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment


def compare(pred, truth, mask):
    h, w = mask.shape
    P = np.asarray(pred).reshape(-1, 4)
    T = np.asarray(truth).reshape(-1, 4)
    lo = np.maximum(P[:, None, :2], T[None, :, :2])
    hi = np.minimum(P[:, None, 2:], T[None, :, 2:])
    it = np.prod(np.maximum(0, hi - lo), axis=2)
    area = lambda b: np.prod(b[:, 2:] - b[:, :2], axis=1)
    iou = it / np.maximum(area(P)[:, None] + area(T)[None, :] - it, 1e-9)
    ok = iou >= 0.5
    ri, ci = linear_sum_assignment(-(ok * (1 + min(iou.shape) + iou)))
    good = {i for i, j in zip(ri, ci, strict=True) if ok[i, j]}
    examples = []
    solid = np.isin(mask, [2, 5, 9, 10, 11])
    covered = np.zeros(mask.shape, dtype=bool)
    for i, q in enumerate(P):
        x, y, X, Y = np.rint(np.clip(q, [0, 0, 0, 0], [w, h, w, h])).astype(int)
        covered[y:Y, x:X] = True
        crop = mask[y:Y, x:X]
        if i in good or not crop.size:
            continue
        wall = float(solid[y:Y, x:X].mean())
        window = float((crop == 3).mean())
        if wall >= 0.8 and window == 0:
            examples.append({"box": q.tolist(), "solid_fraction": wall})
    return {
        "reference_windows": len(T),
        "predictions": len(P),
        "matched": len(good),
        "unmatched_detections": len(P) - len(good),
        "pure_solid_false_windows": len(examples),
        "pure_solid_examples": examples,
        "labeled_solid_pixels": int(solid.sum()),
        "labeled_solid_pixels_under_any_window": int((covered & solid).sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--boxes", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    results = []
    with ZipFile(a.archive) as z:
        for name, entry in json.loads(a.boxes.read_bytes()).items():
            mask = np.asarray(Image.open(io.BytesIO(z.read(name[:-4] + ".png"))))
            h, w = mask.shape
            assert hashlib.sha256(z.read(name)).hexdigest() == entry["sha256"]
            xml = ET.fromstring(
                b"<annotations>" + z.read(name[:-4] + ".xml") + b"</annotations>"
            )
            truth = []
            for item in xml.findall("object"):
                if item.findtext("labelname", "").strip() != "window":
                    continue
                xx = np.array([float(v.text) for v in item.findall("./points/y")]) * w
                yy = np.array([float(v.text) for v in item.findall("./points/x")]) * h
                truth.append([xx.min(), yy.min(), xx.max(), yy.max()])
            # CMP's MATLAB export stores image row in x, column in y.  Check that
            # the visible window label in the publisher's raster lies in the XML boxes.
            union = np.zeros(mask.shape, dtype=bool)
            for x, y, X, Y in truth:
                union[
                    max(0, int(np.floor(y)) - 1) : min(h, int(np.ceil(Y)) + 1),
                    max(0, int(np.floor(x)) - 1) : min(w, int(np.ceil(X)) + 1),
                ] = True
            covered = float(union[mask == 3].mean())
            if covered < 0.98:
                raise ValueError(f"{name}: XML/PNG alignment {covered:.3f}")
            for threshold in [0.24, 0.40]:
                pred = [
                    np.array(q["box"]) * np.tile(np.array([w, h]) / entry["size"], 2)
                    for q in entry["windows"]
                    if q["score"] >= threshold
                ]
                results.append(
                    {
                        "source": name,
                        "min_score": threshold,
                        "xml_covers_visible_png_window_pixels": covered,
                        **compare(pred, truth, mask),
                    }
                )
    a.output.write_text(
        json.dumps(
            {
                "source": "https://cmp.felk.cvut.cz/~tylecr1/facade/",
                "zip_sha256": hashlib.sha256(a.archive.read_bytes()).hexdigest(),
                "receipts": results,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
