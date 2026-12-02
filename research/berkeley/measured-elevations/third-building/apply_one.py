"""Incorporate the single requested crop annotation. No target inventory is read."""

import json

import numpy as np
from PIL import Image
from select_seed import BUILD, HERE, digest, iou, matches

if __name__ == "__main__":
    requested = HERE / "frozen-request.json"
    r = json.loads(requested.read_bytes())
    label = json.loads((HERE / "one-label.json").read_bytes())
    assert label["request_sha256"] == digest(requested) and label["crop_sha256"] == r[
        "crop"
    ]["png_sha256"] == digest(BUILD / "review.png")
    idx = r["selected"]
    pred = r["zero"][idx]
    corrected = [v for i, v in enumerate(r["zero"]) if i != idx]
    novel = []
    seed = None
    near = []
    if label["label"] != "reject":
        a, b, _, _ = r["crop"]["bounds"]
        bb = [
            n + (a if k % 2 == 0 else b)
            for k, n in enumerate(label["box_within_requested_crop"])
        ]
        seed = {
            "class": label["label"],
            "box": bb,
            "panel": pred["panel"],
            "score": 1,
            "source": "one local crop",
        }
        corrected.append(seed)
        image = np.asarray(Image.open(BUILD / "drawing.png").convert("L"))
        regions = json.loads((HERE / "panels.json").read_bytes())["regions"]
        near = matches(image, regions, seed)
        for q in near:
            if not any(
                q["class"] == v["class"]
                and q["panel"] == v["panel"]
                and iou(q["box"], v["box"]) >= 0.3
                for v in corrected
            ):
                novel.append(q)
                corrected.append(q)
    doc = {
        "request_sha256": digest(requested),
        "label_sha256": digest(HERE / "one-label.json"),
        "seed": seed,
        "raw_template_matches": near,
        "added": novel,
        "one": corrected,
    }
    (HERE / "frozen-one.json").write_text(
        json.dumps(doc, sort_keys=True, indent=2) + "\n"
    )
    print(len(near), len(novel), len(corrected))
