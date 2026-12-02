"""Grade three sealed attachments against the blind 2014 digitization and equivalent physical spans."""

import numpy as np
from reconstruct import HERE, ROOT, digest, local_xyz, read, write
from toe_fit import grid_xy


def summarize(errors):
    a = np.array(errors)
    return {
        "n": len(a),
        "mean_horizontal_m": float(np.mean(a)),
        "max_horizontal_m": float(np.max(a)),
    }


def main():
    base = read(HERE / "construction.json")
    second = read(HERE / "geographic-fit.json")
    third = read(HERE / "toe-fit.json")
    refs = read(HERE / "2014-check.json")
    if digest(ROOT / "ortho2014.tif") != refs["source_tif_sha256"]:
        raise ValueError("Changed blind 2014 source")
    pts = read(HERE / "stair-check/results.json")["points"]
    toe = ["low_left_outer", "low_left_front", "low_right_front", "low_right_outer"]

    def initial(ids):
        xyz = np.array([pts[key]["xyz_colmap"] for key in ids])
        return (
            local_xyz(xyz, base) @ np.array(base["world_axes"]) + base["world_origin"]
        )

    stair = initial(toe)
    paving = np.array([m["original_world"] for m in second["marks"][:3]])
    expected_stair = np.array(
        [grid_xy(base, refs["stairs"][key]["xy"]) for key in refs["stair_order"]]
    )
    expected_paving = np.array(
        [grid_xy(base, refs["pavement"][key]["xy"]) for key in refs["pavement_order"]]
    )
    variants = {"map_width": (1, np.eye(3), np.zeros(3))}
    for mode, receipt in [("five_ground", second), ("stereo_toe", third)]:
        variants[mode] = (
            receipt["world_refit_scale"],
            np.array(receipt["world_refit_rotation"]),
            np.array(receipt["world_refit_translation"]),
        )
    result = {}

    def horizontal(points, transform):
        scale, rotation, translation = transform
        return (scale * points @ rotation + translation)[:, [0, 2]]

    for name, transform in variants.items():
        corners = horizontal(stair, transform)
        crossings = horizontal(paving, transform)
        steps = np.linalg.norm(corners - expected_stair, axis=1)
        ground = np.linalg.norm(crossings - expected_paving, axis=1)
        jamb = horizontal(initial(["jamb_left", "jamb_right"]), transform)
        result[name] = {
            "toe": summarize(steps),
            "brick_crossings": summarize(ground),
            "all": summarize(np.r_[steps, ground]),
            "individual_horizontal_errors_m": dict(
                zip(
                    [*toe, *refs["pavement_order"]],
                    np.r_[steps, ground].tolist(),
                    strict=True,
                )
            ),
            "lower_straight_horizontal_m": float(
                np.linalg.norm(corners[2] - corners[1])
            ),
            "lower_outer_horizontal_m": float(np.linalg.norm(corners[3] - corners[0])),
            "door_jamb_horizontal_m": float(np.linalg.norm(jamb[1] - jamb[0])),
        }
    doc = {
        "seals": {
            key: digest(HERE / key)
            for key in [
                "2014-check.json",
                "toe-fit.json",
                "geographic-fit.json",
                "construction.json",
                "stair-check/results.json",
            ]
        },
        "reference_lower_outer_m": float(
            np.linalg.norm(expected_stair[3] - expected_stair[0])
        ),
        "reference_lower_straight_m": float(
            np.linalg.norm(expected_stair[2] - expected_stair[1])
        ),
        "methods": result,
        "main_reference_ambiguity": "Another pale parallel line could be a different tread or trim; the documented main boundary is used for all variants.",
    }
    write(HERE / "independent-grade.json", doc)
    for name, row in result.items():
        print(
            name,
            [
                round(row[k]["mean_horizontal_m"], 3)
                for k in ("toe", "brick_crossings", "all")
            ],
            round(row["lower_outer_horizontal_m"], 3),
            round(row["door_jamb_horizontal_m"], 3),
        )


if __name__ == "__main__":
    main()
