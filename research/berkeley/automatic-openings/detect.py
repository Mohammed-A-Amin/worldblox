"""Generate full-view and overlapping-crop window proposals with fixed detector settings."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL = "IDEA-Research/grounding-dino-tiny"
REV = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
PROMPT = "a window. a door."
SPLIT = Path("research/berkeley/hilgard/capture-split.json")
SOUTH = Path("research/berkeley/south-hall/heldout-2018.json")


def iou(a, b):
    lo_x, lo_y = max(a[0], b[0]), max(a[1], b[1])
    hi_x, hi_y = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, hi_x - lo_x) * max(0, hi_y - lo_y)
    return inter / max(
        1e-12, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


def detect(pixels, prep, model, region, size, crop_number):
    data = prep(images=pixels, text=PROMPT, return_tensors="pt")
    with torch.inference_mode():
        pred = model(**data)
    det = prep.post_process_grounded_object_detection(
        pred,
        data.input_ids,
        threshold=0.24,
        text_threshold=0.20,
        target_sizes=[(pixels.height, pixels.width)],
    )[0]
    out = []
    for label, score, box in zip(det["text_labels"], det["scores"], det["boxes"]):
        if "window" not in str(label).lower() or "door" in str(label).lower():
            continue
        local = box.tolist()
        # Remove cut-off proposals from artificial crop edges. Real image edges are retained.
        x1, y1, x2, y2 = region
        if (
            (x1 > 0 and local[0] < 2)
            or (y1 > 0 and local[1] < 2)
            or (x2 < size[0] and pixels.width - local[2] < 2)
            or (y2 < size[1] and pixels.height - local[3] < 2)
        ):
            continue
        absolute = [local[0] + x1, local[1] + y1, local[2] + x1, local[3] + y1]
        out.append(
            {
                "box": [round(a, 3) for a in absolute],
                "score": round(float(score), 5),
                "crop": crop_number,
            }
        )
    return out


def nms(candidates):
    keep = []
    for row in sorted(candidates, key=lambda r: (-r["score"], r["crop"], r["box"])):
        if all(iou(row["box"], r["box"]) <= 0.5 for r in keep):
            keep.append(row)
    return keep


def read_views(ids, south_cache):
    south = json.loads(SOUTH.read_bytes())
    records = json.loads(SPLIT.read_bytes())["construction"]
    for name in ids:
        if name == "south-2018":
            path = Path("build/south-hall-grade/heldout-2018.jpg")
            digest = south["original_sha256"]
            hash_name = "sha256"
        elif name in ("east-a", "east-b"):
            reference = json.loads(
                Path("worldblox/data/facades/w24024509-controls.json").read_bytes()
            )
            path = south_cache / (name + ".jpg")
            digest = reference["images"][name]["sha256"]
            hash_name = "sha256"
        else:
            if not name.startswith("hilgard-"):
                raise ValueError(f"Unknown photograph alias {name}")
            num = int(name.split("-")[1])
            metadata = next(
                row for row in records if row["file"] == f"File:Hilgard Hall-{num}.jpg"
            )
            digest = metadata["sha1"]
            hash_name = "sha1"
            path = Path(".cache/construction-photos") / (digest + ".jpg")
        if hashlib.new(hash_name, path.read_bytes()).hexdigest() != digest:
            raise ValueError("Source image mismatch")
        image = Image.open(path).convert("RGB")
        image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        yield name, digest, image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("views", nargs="+")
    parser.add_argument("--south-cache", type=Path, default=Path(".cache/facades"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    prep = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, revision=REV, local_files_only=True
    ).eval()
    all_results = {}
    for name, digest, image in read_views(args.views, args.south_cache):
        w, h = image.size
        cw, ch = round(w * 0.625), round(h * 0.625)
        regions = [(0, 0, w, h)] + [
            (x, y, x + cw, y + ch) for y in (0, h - ch) for x in (0, w - cw)
        ]
        scans = [
            detect(image.crop(region), prep, model, region, (w, h), i)
            for i, region in enumerate(regions)
        ]
        all_results[name] = {
            "image_digest": digest,
            "size": [w, h],
            "full": nms(scans[0]),
            "full_and_crops": nms([proposal for scan in scans for proposal in scan]),
        }
        print(
            name,
            len(all_results[name]["full"]),
            len(all_results[name]["full_and_crops"]),
            flush=True,
        )
    args.output.write_text(
        json.dumps(
            {"model": MODEL, "revision": REV, "prompt": PROMPT, "views": all_results},
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
