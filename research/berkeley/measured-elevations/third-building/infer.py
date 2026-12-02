"""Use the frozen F27 detector with three fixed views per elevation."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vision_layout import MODEL, PROMPT, REV, detect

B = Path("build/third-building")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=Path, default=HERE / "panels.json")
    parser.add_argument("--work", type=Path, default=B)
    args = parser.parse_args()
    torch.set_num_threads(2)
    pre = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, revision=REV, local_files_only=True
    ).eval()
    im = Image.open(args.work / "drawing.png").convert("RGB")
    panels = json.loads(args.panels.read_bytes())["regions"]
    rows = []
    for name, (x, y, r, b) in panels.items():
        w = round(0.65 * (r - x))
        scans = [[x, y, r, b], [x, y, x + w, b], [r - w, y, r, b]]
        for i, (a, d, e, f) in enumerate(scans):
            preds = detect(im.crop((a, d, e, f)), model, pre)
            for v in preds:
                v["box"] = [n + ([a, d][k % 2]) for k, n in enumerate(v["box"])]
                v["panel"] = name
                v["crop"] = i
                rows.append(v)
    out = {
        "predictions": rows,
        "model": MODEL,
        "revision": REV,
        "prompt": PROMPT,
        "image_sha256": hashlib.sha256(
            (args.work / "drawing.png").read_bytes()
        ).hexdigest(),
        "inference_calls": 6,
    }
    (args.work / "network.json").write_text(json.dumps(out, indent=2) + "\n")
