"""Check the drawing detector against seven manually located South Hall photo dividers."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from mullions import divider


def run(controls, light=False):
    photo = np.asarray(Image.open(controls["image"]).convert("L"), dtype=float)
    if light:
        photo = 255 - photo
    c,d = controls["vertical_extent"]
    def sample(a,b):
        bounds = (a,b,c,d)
        return [divider(photo,1,1,bounds,strip) for strip in ((0.52,0.78),(0.21,0.36))]
    rows = []
    for a,b,reference in controls["upper_windows"]:
        lower,upper = sample(a,b)
        rows.append(dict(reference=reference,center=(a+b)/2,lower=lower,upper=upper))
    negatives = [sample(a,b) for a,b in controls["masonry"]]
    return dict(windows=rows, masonry=negatives)


if __name__ == "__main__":
    path = Path(__file__).with_name("photo-divider-controls.json")
    controls = json.loads(path.read_bytes())
    print(json.dumps({"dark": run(controls), "light": run(controls,True)},indent=2))
