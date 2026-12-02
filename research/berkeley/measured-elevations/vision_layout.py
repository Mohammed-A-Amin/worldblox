"""Replay the pinned open-vocabulary photo model on archival sheets and on specified wall bands."""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

HERE = Path(__file__).resolve().parent
MODEL = "IDEA-Research/grounding-dino-tiny"
REV = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
PROMPT = "a window. a door."


def detect(im, model, prep):
    data = prep(images=im, text=PROMPT, return_tensors="pt")
    with torch.inference_mode():
        pred = model(**data)
    result = prep.post_process_grounded_object_detection(
        pred,
        data.input_ids,
        threshold=0.24,
        text_threshold=0.20,
        target_sizes=[(im.height, im.width)],
    )[0]
    return [
        {"label": str(k), "score": float(s), "box": npbox.tolist()}
        for k, s, npbox in zip(result["text_labels"], result["scores"], result["boxes"])
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    torch.set_num_threads(2)
    prep = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, revision=REV, local_files_only=True
    ).eval()
    start = time.perf_counter()
    cases = json.loads((HERE / "layout-controls.json").read_bytes())["cases"]
    full = {}
    panels = {}
    for c in cases:
        p = c["input"]
        im = Image.open(p).convert("RGB")
        im = im.resize(
            (1300, round(im.height * 1300 / im.width)), Image.Resampling.LANCZOS
        )
        if p not in full:
            full[p] = detect(im, model, prep)
        x, y, r, b = c["panel"]
        h = b - y
        pad = round(0.1 * h)
        cx = max(0, x - pad)
        cy = max(0, y - pad)
        region = (cx, cy, min(im.width, r + pad), min(im.height, b + pad))
        preds = detect(im.crop(region), model, prep)
        for v in preds:
            v["box"] = [q + (cx if k % 2 == 0 else cy) for k, q in enumerate(v["box"])]
        panels[c["id"]] = preds
        print(c["id"], len(preds), flush=True)
    a.out.write_text(
        json.dumps(
            {
                "model": MODEL,
                "revision": REV,
                "prompt": PROMPT,
                "box_threshold": 0.24,
                "text_threshold": 0.20,
                "device": "CPU, two threads",
                "elapsed_seconds_after_loading": time.perf_counter() - start,
                "full": full,
                "panels": panels,
            },
            indent=2,
        )
        + "\n"
    )
