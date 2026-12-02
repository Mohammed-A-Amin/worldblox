"""Locate vertical dividers in registered elevation rasters and score a separate pane strip."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def divider(image, xscale, yscale, bounds, band):
    a, b, c, d = bounds
    xs = np.arange(np.ceil((a + 0.27 * (b-a)) * xscale),
                   np.floor((a + 0.73 * (b-a)) * xscale) + 1, dtype=int)
    ys = np.arange(np.ceil((c + band[0] * (d-c)) * yscale),
                   np.floor((c + band[1] * (d-c)) * yscale) + 1, dtype=int)
    if len(ys) < 3 or not len(xs):
        return None
    strip = image[ys]
    flank = max(2, round(1.6*xscale))
    contrast = (strip[:, xs-flank] + strip[:, xs+flank]) / 2 - strip[:, xs]
    scores = np.median(contrast, axis=0)
    best = int(np.argmax(scores))
    if scores[best] < 16 or (contrast[:,best] > 8).mean() < 0.70:
        return None
    # Estimate the dark line's subpixel center using its contiguous high-response core.
    left = right = best
    while left and scores[left-1] >= 0.5*scores[best]:
        left -= 1
    while right+1 < len(scores) and scores[right+1] >= 0.5*scores[best]:
        right += 1
    core = slice(left,right+1)
    return float(np.average(xs[core]+0.5, weights=scores[core]) / xscale)


def extract(record, folder, horizontal=False):
    checks = []
    for side in record["elevations"]:
        page = side["page"]
        with Image.open(folder/f"p{page}-small.png") as small:
            w,h = small.size
        image = np.asarray(Image.open(folder/f"p{page}.png").convert("L"), dtype=float)
        ys,xs = image.shape[0]/h, image.shape[1]/w
        for group in side["groups"]:
            if group.get("subdivide") != 2:
                continue
            (a,b), = group["bays"]
            (c,d), = group["rows"]
            middle = (a+b)/2
            fractions = []
            crossbars = []
            for lo,hi in [(a,middle-1.4),(middle+1.4,b)]:
                bounds = (lo,hi,c,d)
                fitted = divider(image,xs,ys,bounds,(0.52,0.78))
                reference = divider(image,xs,ys,bounds,(0.21,0.36))
                fractions.append(0.5 if fitted is None else (fitted-lo)/(hi-lo))
                checks.append(dict(side=side["side"], center=(lo+hi)/2, fitted=fitted,
                                   reference=reference, probe_y=c+0.28*(d-c)))
                if horizontal:
                    transposed = (c, d, lo, hi)
                    bar = divider(image.T,ys,xs,transposed,(0.18,0.34))
                    other = divider(image.T,ys,xs,transposed,(0.67,0.81))
                    crossbars.append(0.57 if bar is None else (d-bar)/(d-c))
                    checks[-1].update(bar_fitted=bar, bar_reference=other,
                                      bar_probe_x=lo+0.74*(hi-lo))
            if horizontal:
                group["crossbar_fractions"] = crossbars
            group["divider_fractions"] = fractions
    return checks


if __name__ == "__main__":
    folder, input_file, output, check_file = map(Path,sys.argv[1:5])
    record = json.loads(input_file.read_bytes())
    checks = extract(record,folder,"--horizontal" in sys.argv[5:])
    output.write_text(json.dumps(record,indent=2))
    check_file.write_text(json.dumps(checks,indent=2))
