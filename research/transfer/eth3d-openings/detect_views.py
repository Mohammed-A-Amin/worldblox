"""Run the same frozen Berkeley detector on an explicit caller-selected image split."""

import argparse
import hashlib
import json
import sys
from time import perf_counter
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "berkeley/automatic-openings")
)
from detect import MODEL, REV, detect, nms

SRC = Path("build/eth3d-courtyard/courtyard/images/dslr_images_undistorted")
SPLIT = Path(__file__).with_name("split.json")
if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--stage", choices=["construction", "evaluation_image"], required=True
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--sliced", action="store_true", help="Add four fixed overlapping crops"
    )
    cli.add_argument("--whole-output", type=Path, help="Save the shared full-image arm")
    cli.add_argument("--timing", type=Path)
    cli.add_argument("--split", type=Path, default=SPLIT)
    args = cli.parse_args()
    split = json.loads(args.split.read_bytes())
    names = split[args.stage]
    names = [names] if isinstance(names, str) else names
    torch.set_num_threads(2)
    start = perf_counter()
    prep = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, revision=REV, local_files_only=True
    ).eval()
    timing = {"model_load_s": perf_counter() - start, "forwards_s": {}}
    out, whole = {}, {}
    for name in names:
        path = SRC / name
        im = Image.open(path).convert("RGB")
        im.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        w, h = im.size
        cw, ch = round(w * 0.625), round(h * 0.625)
        regions = [(0, 0, w, h)]
        if args.sliced:
            regions += [
                (x, y, x + cw, y + ch) for y in (0, h - ch) for x in (0, w - cw)
            ]
        rows, times = [], []
        for i, region in enumerate(regions):
            stamp = perf_counter()
            rows.extend(detect(im.crop(region), prep, model, region, (w, h), i))
            times.append(perf_counter() - stamp)
            if i == 0:
                whole[name] = {
                    "size": [w, h],
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "windows": nms(rows),
                }
        timing["forwards_s"][name] = times
        out[name] = {**whole[name], "windows": nms(rows)}
        print(name, len(whole[name]["windows"]), len(out[name]["windows"]), flush=True)
    for file, data in [
        (args.output, out),
        (args.whole_output, whole),
        (args.timing, timing),
    ]:
        if file:
            file.write_text(json.dumps(data, sort_keys=True, indent=1) + "\n")
