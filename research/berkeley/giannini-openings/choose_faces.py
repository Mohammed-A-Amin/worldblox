"""Select source-supported front faces, then grade the previously unseen image separately."""

import hashlib

import numpy as np

from geometry import images, model
from grade import grade
from fit import export
from views import AUDIT, OUT, read, write


def main():
    x = read("selection-paired-geometry.json")
    y = read("selection-union-geometry.json")
    by_id = {r["id"]: r for r in y["rows"]}
    selected = []
    for r in x["rows"]:
        if "multi" in r:
            selected.append({**r, "selected_support": "anchor"})
        elif "multi" in by_id[r["id"]]:
            selected.append({**by_id[r["id"]], "selected_support": "expanded"})
    ids = [
        *AUDIT,
        read("extra-camera.json")["index"],
        read("union-camera.json")["index"],
        read("selection-camera.json")["index"],
    ]
    for source in [x, y]:
        assert all(str(i) not in source["supporting_camera_observations"] for i in ids)
    labels = {
        **read("audit-labels.json"),
        **read("extra-labels.json"),
        **read("union-labels.json"),
        **read("selection-labels.json"),
    }
    cams = images(model(), ids)
    grades = {}
    for arm, rows in (
        ("narrow", x["rows"]),
        ("expanded", y["rows"]),
        ("selection", selected),
    ):
        grades[arm] = {
            i: grade(cam, labels[str(i)], rows, "multi") for i, cam in cams.items()
        }
    # Distinguish a new pixel observation from a changed crop at the same station.
    names = {m["source"] for v in grades["selection"].values() for m in v["matches"]}
    target = np.median(np.vstack([r["multi"] for r in selected if r["id"] in names]), 0)
    training = images(model(), x["construction"])
    separations = {}
    for i, cam in cams.items():
        a = cam.projection_center() - target
        distance, j = min(
            (np.linalg.norm(cam.projection_center() - v.projection_center()), j)
            for j, v in training.items()
        )
        b = training[j].projection_center() - target
        angle = np.rad2deg(
            np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
        )
        separations[i] = {
            "nearest_source_camera_center": j,
            "separation_source_units": distance,
            "baseline_over_test_range": distance / np.linalg.norm(a),
            "angular_difference_at_opening_deg": angle,
        }
    write("independent-cameras.json", separations)
    count = export(selected, "multi", "selection-final-")
    path = OUT / "giannini-selection-final-multi.glb"
    write(
        "selection-geometry.json",
        {
            "frame": x["frame"],
            "geometry": selected,
            "glb": str(path),
            "glb_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "mesh_count": count,
        },
    )
    write("selection-evaluation.json", {"new_pose": ids[-1], "evaluation": grades})
    print(
        {
            a: [
                (i, len(r["matches"]), r["labels"], r["scored_proposals"])
                for i, r in g.items()
            ]
            for a, g in grades.items()
        }
    )


if __name__ == "__main__":
    main()
