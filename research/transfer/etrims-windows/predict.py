"""Predict windows from each JPEG without reading annotation files."""

import argparse
import io
import json
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from time import perf_counter
from zipfile import ZipFile

import torch
import transformers
from PIL import Image

HERE = Path(__file__).resolve().parent
DETECT = HERE.parents[1] / "berkeley/automatic-openings/detect.py"
ARCHIVE = Path(".cache/etrims/source.zip")
ROOT = "etrims-db_v1/images/08_etrims-ds/"


def main(out, cmp_archive=None):
    out.mkdir(parents=True, exist_ok=True)
    api = run_path(str(DETECT))
    torch.set_num_threads(2)
    model = (
        api["AutoModelForZeroShotObjectDetection"]
        .from_pretrained(api["MODEL"], revision=api["REV"], local_files_only=True)
        .eval()
    )
    processor = api["AutoProcessor"].from_pretrained(
        api["MODEL"], revision=api["REV"], local_files_only=True
    )
    if cmp_archive:
        split = json.loads((HERE / "cmp-split.json").read_bytes())
        if sha256(cmp_archive.read_bytes()).hexdigest() != split["archive_sha256"]:
            raise ValueError("Changed CMP images")
    with ZipFile(cmp_archive or ARCHIVE) as z:
        files = (
            split["members"]
            if cmp_archive
            else sorted(
                name
                for name in z.namelist()
                if name.startswith(ROOT) and name.lower().endswith(".jpg")
            )
        )
        if len(files) != (40 if cmp_archive else 60):
            raise ValueError("Incomplete image selection")
        for name in files:
            image_id = Path(name).stem
            destination = out / (image_id + ".json")
            raw = z.read(name)
            key = {
                "image_sha256": sha256(raw).hexdigest(),
                "detector_code_sha256": sha256(DETECT.read_bytes()).hexdigest(),
                "model": api["MODEL"],
                "revision": api["REV"],
                "prompt": api["PROMPT"],
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
            }
            if destination.exists():
                if json.loads(destination.read_bytes())["key"] != key:
                    raise ValueError(f"Stale model or photo for {image_id}")
                continue
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            original = img.size
            img.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
            w, h = img.size
            cw, ch = round(w * 0.625), round(h * 0.625)
            regions = [(0, 0, w, h)] + [
                (x, y, x + cw, y + ch) for y in (0, h - ch) for x in (0, w - cw)
            ]
            scans = []
            elapsed = []
            for i, region in enumerate(regions):
                start = perf_counter()
                scans.append(
                    api["detect"](img.crop(region), processor, model, region, (w, h), i)
                )
                elapsed.append(perf_counter() - start)
            row = {
                "id": image_id,
                "key": key,
                "original_size": original,
                "size": img.size,
                "scans": scans,
                "elapsed_seconds": elapsed,
            }
            temporary = destination.with_suffix(".partial")
            temporary.write_text(json.dumps(row, sort_keys=True) + "\n")
            temporary.replace(destination)
            print(image_id, [len(s) for s in scans], round(sum(elapsed), 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cmp-archive", type=Path)
    args = parser.parse_args()
    main(args.output, args.cmp_archive)
