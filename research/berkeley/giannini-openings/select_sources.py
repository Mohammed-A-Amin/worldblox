"""Choose four real source views by calibrated baseline and target visibility alone."""

import hashlib
import sys

import numpy as np
import requests

from geometry import images, model, project, triangulate
from views import AUDIT, HERE, TRAIN, OUT, name, read, write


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
    reference = np.median(project(ref, pts)[0], axis=0)
    right = ref.cam_from_world().rotation.matrix()[0]
    exclude = [*TRAIN, *AUDIT, read("extra-camera.json")["index"]]
    chosen = []
    for sign, goal in ((-1, 10), (1, 10), (-1, 22), (1, 22)):
        opts = []
        for im in m.images.values():
            i = int(im.name[6:11])
            if min(abs(i - n) for n in exclude) < 6:
                continue
            B = im.projection_center() - S
            ratio = np.linalg.norm(B) / np.linalg.norm(A)
            angle = np.rad2deg(
                np.arccos(np.clip(A @ B / np.linalg.norm(A) / np.linalg.norm(B), -1, 1))
            )
            if np.sign((B - A) @ right) != sign or not (
                0.6 <= ratio <= 1.6 and 6 <= angle <= 32
            ):
                continue
            pix, z = project(im, pts)
            inside = (
                (z > 0)
                & (pix[:, 0] > 50)
                & (pix[:, 0] < 950)
                & (pix[:, 1] > 35)
                & (pix[:, 1] < 630)
            )
            if inside.mean() < 0.9:
                continue
            cent = np.median(pix, 0)
            loss = (
                abs(angle - goal)
                + 12 * abs(np.log(ratio))
                + 10 * np.linalg.norm((cent - reference) / [1000, 665])
            )
            opts.append((loss, i, angle, ratio, float(inside.mean())))
        if not opts:
            continue
        _, i, a, ratio, visible = min(opts)
        exclude.append(i)
        chosen.append(
            {"i": i, "angle_deg": a, "range_ratio": ratio, "visible_fraction": visible}
        )
    sys.path.insert(0, str(HERE.parent / "giannini-views"))
    from fetch import BASE

    for row in chosen:
        i = row["i"]
        p = OUT / "supplement" / name(i)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            resp = requests.get(BASE + "images/" + name(i), timeout=45)
            resp.raise_for_status()
            p.write_bytes(resp.content)
        row["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    write("supplement.json", chosen)
    print(chosen)


if __name__ == "__main__":
    main()
