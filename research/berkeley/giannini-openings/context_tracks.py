"""Use the unlabelled local camera reconstruction to measure the scarce depth around a source proposal."""

from collections import Counter

import numpy as np

from geometry import project, rays
from views import AUDIT, read


def measured(m, anchor, extra_sources=(), excluded_images=()):
    excluded = {*AUDIT, read("extra-camera.json")["index"], *excluded_images}
    poses = {i: im for i, im in m.images.items() if int(im.name[6:11]) not in excluded}
    # Reuse each measured fisheye ray once. Original XYZ and held-back observations are never accessed.
    entries = {}
    for i, im in poses.items():
        entries[i] = {}
    track_anchors = {}
    for source in [anchor, *extra_sources]:
        for p in source.points2D:
            if p.has_point3D():
                track_anchors.setdefault(p.point3D_id, source.image_id)
    for key in track_anchors:
        for t in m.point3D(key).track.elements:
            if t.image_id in poses:
                entries[t.image_id][t.point2D_idx] = None
    for i, coords in entries.items():
        if not coords:
            continue
        im = poses[i]
        keys = list(coords)
        uv = np.array([im.points2D[j].xy for j in keys]) * np.array(
            [1000 / 3008, 665 / 2000]
        )
        vectors = rays(im, uv)
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        entries[i] = {j: (i, v, u) for j, v, u in zip(keys, vectors, uv)}
    xyz = []
    ids = []
    use = Counter()
    for key, first in track_anchors.items():
        obs = [
            entries[t.image_id][t.point2D_idx]
            for t in m.point3D(key).track.elements
            if t.image_id in poses
        ]
        if len(obs) < 2:
            continue
        possible = np.array([o[1] for o in obs])
        selected = [next(j for j, o in enumerate(obs) if o[0] == first)]
        sep = np.array(possible @ possible[selected[0]])
        while len(selected) < min(6, len(obs)):
            sep[selected] = 2
            j = int(np.argmin(sep))
            selected.append(j)
            sep = np.maximum(sep, possible @ possible[j])
        obs = [obs[j] for j in selected]
        v = possible[selected]
        if np.min(v @ v.T) > np.cos(np.deg2rad(1)):
            continue
        centers = np.array([poses[o[0]].projection_center() for o in obs])
        ortho = np.eye(3) - v[:, :, None] * v[:, None, :]
        point = np.linalg.lstsq(
            ortho.sum(0), np.einsum("nij,nj->i", ortho, centers), rcond=None
        )[0]
        if any(
            (q := project(poses[i], point))[1][0] <= 0
            or np.linalg.norm(q[0][0] - uv) > 2
            for i, _, uv in obs
        ):
            continue
        xyz.append(point)
        ids.append(key)
        use.update(int(poses[i].name[6:11]) for i, _, _ in obs)
    return np.array(xyz), ids, dict(sorted(use.items()))
