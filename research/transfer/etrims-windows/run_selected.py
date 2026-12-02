"""Run the learned four-pass facade proposal stage on real photographs."""

import argparse
import io
import json
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from time import perf_counter
from zipfile import ZipFile

import torch
from PIL import Image

from worldblox.window_priority import skip_crop

HERE = Path(__file__).resolve().parent
DETECT = HERE.parents[1] / "berkeley/automatic-openings/detect.py"


def scan(raw, api, processor, detector, policy):
    original = Image.open(io.BytesIO(raw)).convert("RGB")
    image = original.copy()
    image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    w, h = image.size
    cw, ch = round(w * 0.625), round(h * 0.625)
    regions = [(x, y, x + cw, y + ch) for y in (0, h - ch) for x in (0, w - cw)]
    start = perf_counter()
    full = api["detect"](image, processor, detector, (0, 0, w, h), (w, h), 0)
    omit = skip_crop(original, api["nms"](full), (w, h), policy)
    scanned = [0]
    proposals = list(full)
    for i, area in enumerate(regions):
        if i != omit:
            proposals.extend(
                api["detect"](
                    image.crop(area), processor, detector, area, (w, h), i + 1
                )
            )
            scanned.append(i + 1)
    return {
        "input_sha256": sha256(raw).hexdigest(),
        "image_size": original.size,
        "detector_size": image.size,
        "skip": omit,
        "model_calls": scanned,
        "detections": api["nms"](proposals),
        "elapsed_seconds": perf_counter() - start,
    }


def main(args):
    api = run_path(str(DETECT))
    torch.set_num_threads(2)
    processor = api["AutoProcessor"].from_pretrained(
        api["MODEL"], revision=api["REV"], local_files_only=True
    )
    detector = (
        api["AutoModelForZeroShotObjectDetection"]
        .from_pretrained(api["MODEL"], revision=api["REV"], local_files_only=True)
        .eval()
    )
    policy_path = HERE / "priority-model.json"
    policy = json.loads(policy_path.read_bytes())
    if args.replay:
        split = json.loads((HERE / "cmp-split.json").read_bytes())
        if sha256(args.replay.read_bytes()).hexdigest() != split["archive_sha256"]:
            raise ValueError("Changed test source")
        with ZipFile(args.replay) as z:
            inputs = [(n, z.read(n)) for n in split["members"][:8]]
    else:
        inputs = [(str(p), p.read_bytes()) for p in args.images]
    receipts = {}
    for name, raw in inputs:
        row = scan(raw, api, processor, detector, policy)
        receipts[name] = row
        if args.replay:
            old = json.loads(
                (
                    Path("build/etrims-windows/cmp-predictions")
                    / (Path(name).stem + ".json")
                ).read_bytes()
            )
            if row["input_sha256"] != old["key"]["image_sha256"]:
                raise ValueError("Source mismatch")
            matched = api["nms"](
                [r for j in row["model_calls"] for r in old["scans"][j]]
            )
            if len(row["model_calls"]) != 4 or matched != row["detections"]:
                raise ValueError("Live stage differs from the selected preview")
            row["matched_replayed_boxes"] = len(matched)
        print(
            Path(name).name,
            row["model_calls"],
            len(row["detections"]),
            round(row["elapsed_seconds"], 2),
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "model": api["MODEL"],
                "revision": api["REV"],
                "priority_sha256": sha256(policy_path.read_bytes()).hexdigest(),
                "views": receipts,
            },
            sort_keys=True,
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--images", nargs="+", type=Path)
    g.add_argument("--replay", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    main(cli.parse_args())
