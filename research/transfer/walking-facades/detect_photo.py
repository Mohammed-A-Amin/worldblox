"""Run the existing frozen whole-photo opening detector on arbitrary image inputs."""
import json
import sys
from hashlib import sha256
from pathlib import Path
from runpy import run_path

from PIL import Image
import torch

if __name__ == "__main__":
    api = run_path("research/berkeley/automatic-openings/detect.py")
    torch.set_num_threads(2)
    settings = dict(revision=api["REV"], local_files_only=True)
    model = api["AutoModelForZeroShotObjectDetection"].from_pretrained(api["MODEL"], **settings).eval()
    processor = api["AutoProcessor"].from_pretrained(api["MODEL"], **settings)
    rows = {}
    for path in map(Path, sys.argv[1:]):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        cw, ch = round(.625*w), round(.625*h)
        regions = [(0, 0, w, h)] + [(x, y, x+cw, y+ch) for y in (0, h-ch) for x in (0, w-cw)]
        scans = [api["detect"](image.crop(region), processor, model, region, image.size, index)
                 for index, region in enumerate(regions)]
        rows[path.stem] = dict(sha256=sha256(path.read_bytes()).hexdigest(), boxes=api["nms"](scans[0]),
                               sliced=api["nms"]([box for scan in scans for box in scan]))
    print(json.dumps(dict(model=api["MODEL"], revision=api["REV"], images=rows), indent=2))
