"""Reserve an additional geometry-ranked test pose before the expanded sparse-track hypothesis is graded."""

import hashlib
import sys

import numpy as np
import requests
from PIL import Image

from geometry import images, model, project, triangulate
from views import AUDIT, HERE, OUT, TRAIN, name, read, write


def main():
    m = model()
    ref = images(m, [230])[230]
    xyz, _ = triangulate(m)
    uv, z = project(ref, xyz)
    pts = xyz[
        (uv[:, 0] > 335)
        & (uv[:, 0] < 630)
        & (uv[:, 1] > 95)
        & (uv[:, 1] < 310)
        & (z > 0)
    ]
    S = np.median(pts, 0)
    A = ref.projection_center() - S
    excludes = [
        *TRAIN,
        *AUDIT,
        read("extra-camera.json")["index"],
        *[r["i"] for r in read("supplement.json")],
    ]
    final = "--selection" in sys.argv
    if final:
        excludes.append(read("union-camera.json")["index"])
    target, preferred, lo, hi = (15, 0.87, 0.60, 1.02) if final else (27, 1, 0.7, 1.6)
    options = []
    for im in m.images.values():
        i = int(im.name[6:11])
        B = im.projection_center() - S
        if min(abs(i - n) for n in excludes) < (4 if final else 6):
            continue
        a = np.rad2deg(
            np.arccos(np.clip(A @ B / np.linalg.norm(A) / np.linalg.norm(B), -1, 1))
        )
        ratio = np.linalg.norm(B) / np.linalg.norm(A)
        if not ((6 if final else 12) <= a <= 38 and lo <= ratio <= hi):
            continue
        pu, pz = project(im, pts)
        inside = (
            (pz > 0)
            & (pu[:, 0] > 50)
            & (pu[:, 0] < 950)
            & (pu[:, 1] > 35)
            & (pu[:, 1] < 630)
        ).mean()
        if inside < 0.9:
            continue
        score = (
            abs(a - target)
            + (25 if final else 12) * abs(np.log(ratio / preferred))
            + 10 * np.linalg.norm((np.median(pu, axis=0) - [500, 250]) / [1000, 665])
        )
        options.append((score, i, ratio, a, inside))
    _, i, ratio, a, v = min(options)
    write(
        "selection-camera.json" if final else "union-camera.json",
        {
            "index": i,
            "eligible": len(options),
            "range_ratio": ratio,
            "angle_deg": a,
            "visibility": v,
        },
    )
    sys.path.insert(0, str(HERE.parent / "giannini-views"))
    from fetch import BASE

    p = OUT / "audit" / name(i)
    if not p.exists():
        resp = requests.get(BASE + "images/" + name(i), timeout=45)
        resp.raise_for_status()
        p.write_bytes(resp.content)
    im = Image.open(p)
    im.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    im.save(OUT / f"audit-{i}.jpg")
    print(i, hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
