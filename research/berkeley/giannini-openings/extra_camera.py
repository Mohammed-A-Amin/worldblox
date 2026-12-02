"""Select an extra evaluation camera geometrically without loading any candidate photograph."""

import sys

import numpy as np
import requests
from PIL import Image

from views import AUDIT, HERE, OUT, TRAIN, name, write
from geometry import images, model, project, triangulate


def main():
    m = model()
    cams = images(m, TRAIN)
    ref = cams[230]
    points, _ = triangulate(m)
    uv, z = project(ref, points)
    collar = (
        (uv[:, 0] > 335)
        & (uv[:, 0] < 630)
        & (uv[:, 1] > 95)
        & (uv[:, 1] < 310)
        & (z > 0)
    )
    pts = points[collar]
    S = np.median(pts, axis=0)
    A = ref.projection_center() - S
    rows = []
    for im in m.images.values():
        i = int(im.name[6:11])
        if min(abs(i - n) for n in (*TRAIN, *AUDIT)) < 10:
            continue
        B = im.projection_center() - S
        a = np.rad2deg(
            np.arccos(np.clip(A @ B / np.linalg.norm(A) / np.linalg.norm(B), -1, 1))
        )
        baseline = np.linalg.norm(A - B) / np.linalg.norm(A)
        if not (8 <= a <= 32 and baseline >= 0.1):
            continue
        pix, z = project(im, pts)
        inside = (
            (z > 0)
            & (pix[:, 0] > 50)
            & (pix[:, 0] < 950)
            & (pix[:, 1] > 30)
            & (pix[:, 1] < 635)
        )
        if inside.mean() < 0.85:
            continue
        rows.append((abs(a - 18), i, float(inside.mean()), float(baseline), float(a)))
    _, index, visible, baseline, angle = min(rows)
    write(
        "extra-camera.json",
        {
            "index": index,
            "angle_deg": angle,
            "baseline_over_range": baseline,
            "visible_fraction": visible,
            "eligible": len(rows),
            "role": "additional_evaluation",
        },
    )
    sys.path.insert(0, str(HERE.parent / "giannini-views"))
    from fetch import BASE

    p = OUT / "audit" / name(index)
    if not p.exists():
        req = requests.get(BASE + "images/" + name(index), timeout=45)
        req.raise_for_status()
        p.write_bytes(req.content)
    img = Image.open(p)
    img.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    img.save(OUT / f"audit-{index}.jpg")
    print(index, angle, visible)


if __name__ == "__main__":
    main()
