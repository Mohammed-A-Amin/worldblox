"""Evaluate the frozen single-image detector on a deterministic slice of official CMP facades."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "berkeley/automatic-openings")
)
from detect import detect, nms, MODEL, REV

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, revision=REV, local_files_only=True
    ).eval()
    out = {}
    with ZipFile(a.archive) as z:
        names = sorted(
            f
            for f in z.namelist()
            if f.endswith(".jpg") and f[:-4] + ".xml" in z.namelist()
        )[::37][:11]
        for n in names:
            raw = z.read(n)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
            w, h = im.size
            out[n] = {
                "size": [w, h],
                "sha256": hashlib.sha256(raw).hexdigest(),
                "windows": nms(detect(im, proc, model, (0, 0, w, h), (w, h), 0)),
            }
            print(n, len(out[n]["windows"]), flush=True)
    a.output.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
