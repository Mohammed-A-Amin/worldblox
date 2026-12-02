"""Choose source and evaluation photographs from released calibration only."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eth3d-openings"))
from fit import DATA, cameras, project

from worldblox.export import write_json

TARGET = "DSC_0307.JPG"


def sightlines(points, center):
    directions = points - center
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def sample_volume(cam):
    x, y = np.meshgrid(np.linspace(100, 900, 5), np.linspace(66.6, 599.4, 5))
    rays = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)])
    world = rays @ np.linalg.inv(cam["K"]).T @ cam["R"]
    return np.vstack([cam["center"] + depth * world for depth in (6, 12, 24)])


def choose():
    files = sorted(
        p.name for p in (DATA / "images/dslr_images_undistorted").glob("*.JPG")
    )
    cams = cameras(files, {key: [1000, 666] for key in files})
    target = cams[TARGET]
    previous = set(range(286, 295)) | set(range(300, 308)) | {321}
    eligible = [name for name in files if int(Path(name).stem[4:]) not in previous]
    distances = {
        k: float(np.linalg.norm(cams[k]["center"] - target["center"])) for k in eligible
    }
    extra = min(
        (n for n in eligible if distances[n] <= 12),
        key=lambda n: (-np.dot(cams[n]["R"][2], target["R"][2]), distances[n], n),
    )
    sources = [n for n in eligible if n != extra]
    nearest = sorted(sources, key=lambda n: (distances[n], n))[:3]
    points = sample_volume(target)
    visible, directions = {}, {}
    for key in sources:
        xy, depth = project(cams[key]["P"], points)
        visible[key] = (depth > 0) & ((xy > [30, 19.98]) & (xy < [970, 646.02])).all(
            axis=1
        )
        directions[key] = sightlines(points, cams[key]["center"])
    ref = min(sources, key=lambda k: (-visible[k].sum(), k))

    def score(peers):
        verified = []
        for k in peers:
            cosine = np.einsum("ij,ij->i", directions[k], directions[ref])
            angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            verified.append(visible[k] & visible[ref] & (angle >= 3) & (angle <= 45))
        return (
            -int((verified[0] | verified[1]).sum()),
            -int((verified[0] & verified[1]).sum()),
            -sum(int(visible[k].sum()) for k in peers),
            peers,
        )

    peers = min(combinations((k for k in sources if k != ref), 2), key=score)
    rows = {
        "nearest": nearest,
        "coverage": [ref, *peers],
        "existing": ["DSC_0302.JPG", "DSC_0304.JPG", "DSC_0305.JPG"],
    }
    for k, names in rows.items():
        write_json(
            HERE / (k + "-split.json"),
            {"construction": names, "evaluation_image": extra},
        )
    return {
        "query": TARGET,
        "reserved": extra,
        "reference_samples": int(visible[ref].sum()),
        "covered_with_one_peer": -score(peers)[0],
        "covered_with_two_peers": -score(peers)[1],
        "total_samples": len(points),
        "sources": rows,
        "candidate_count": len(sources),
        "distances_m": distances,
    }


if __name__ == "__main__":
    result = choose()
    write_json(HERE / "selection.json", result)
    print(result["reserved"], result["sources"], result["covered_with_one_peer"])
