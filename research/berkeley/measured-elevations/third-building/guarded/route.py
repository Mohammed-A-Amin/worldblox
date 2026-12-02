"""Request at most one local outline when other semantic detections confirm a repeated family."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from select_seed import baselines, digest, iou, matches, surrounds

BUILD = Path("build/third-building-guarded")


def family(pixels, regions, seed, zero):
    relatives = [
        m
        for m in matches(pixels, regions, seed)
        if m["panel"] != seed["panel"] or iou(seed["box"], m["box"]) < 0.3
    ]
    confirmed = {}
    novel = []
    for m in relatives:
        overlap = [
            (iou(n["box"], m["box"]), i, n)
            for i, n in enumerate(zero)
            if n["panel"] == m["panel"]
        ]
        strong = [
            (q, i) for q, i, n in overlap if q >= 0.5 and n["class"] == m["class"]
        ]
        if strong:
            _, j = max(strong)
            confirmed[j] = max(confirmed.get(j, -1), m["score"])
        elif not any(q >= 0.3 for q, _, _ in overlap):
            novel.append(m)
    eligible = []
    if len(confirmed) >= 2 and 1 <= len(novel) <= len(confirmed):
        eligible = [m for m in novel if m["score"] >= min(confirmed.values())]
    return {
        "corroborated_detector_ids": sorted(confirmed),
        "corroboration_scores": list(confirmed.values()),
        "novel_count": len(novel),
        "qualified_novel": eligible,
    }


def run():
    n = json.loads((BUILD / "network.json").read_bytes())
    regions = json.loads((HERE / "panels.json").read_bytes())["regions"]
    image = Image.open(BUILD / "drawing.png")
    assert digest(BUILD / "drawing.png") == n["image_sha256"]
    px = np.asarray(image.convert("L"))
    zero = baselines(n, regions)
    evaluated = []
    for i, seed in enumerate(zero):
        x, y, r, b = seed["box"]
        l, t, e, f = regions[seed["panel"]]
        if (
            seed["score"] < 0.30
            or x <= l + 1
            or y <= t + 1
            or r >= e - 1
            or b >= f - 1
            or r - x > 0.4 * (e - l)
            or b - y > 0.4 * (f - t)
        ):
            continue
        evaluated.append(
            {"id": i, "score": seed["score"], **family(px, regions, seed, zero)}
        )
    eligible = [r for r in evaluated if r["qualified_novel"]]
    eligible.sort(
        key=lambda a: (
            -len(a["corroborated_detector_ids"]),
            -max(k["score"] for k in a["qualified_novel"]),
            -a["score"],
            a["id"],
        )
    )
    sel = eligible[0]["id"] if eligible else None
    crop = None
    if sel is not None:
        bb = surrounds(zero[sel]["box"], image)
        image.crop(bb).save(BUILD / "review.png")
        crop = {"box": bb, "digest": digest(BUILD / "review.png")}
    return {
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "rule_sha256": digest(Path(__file__)),
        "fixed_template_method_sha256": digest(HERE.parent / "select_seed.py"),
        "input_sha256": n["image_sha256"],
        "source_tiff_sha256": digest(
            Path(".cache/measured-elevations/wiener-northwest.tif")
        ),
        "model_sha256": digest(BUILD / "network.json"),
        "zero": zero,
        "candidates": evaluated,
        "selected": sel,
        "crop": crop,
    }


if __name__ == "__main__":
    data = run()
    (HERE / "frozen-request.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n"
    )
    print(
        "Original",
        len(data["zero"]),
        "evaluated",
        len(data["candidates"]),
        "requested",
        data["selected"],
        data["crop"],
    )
    print(
        [
            (
                d["id"],
                len(d["corroborated_detector_ids"]),
                d["novel_count"],
                len(d["qualified_novel"]),
            )
            for d in data["candidates"]
        ]
    )
