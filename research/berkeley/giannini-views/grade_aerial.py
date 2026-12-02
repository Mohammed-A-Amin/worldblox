"""Check geographic positions and stair widths independently in the 2017 orthophoto."""

import numpy as np
from reconstruct import HERE, ROOT, digest, read, write


def run():
    original = read(HERE / "construction.json")
    fit = read(HERE / "geographic-fit.json")
    labels = read(HERE / "2017-check.json")
    origin = np.array(original["world_origin"])
    axes = np.array(original["world_axes"])
    R = np.array(fit["world_refit_rotation"])
    s = fit["world_refit_scale"]
    t = np.array(fit["world_refit_translation"])
    results = []
    for mark, (x, y) in zip(
        fit["marks"], labels["points_in_geographic_marks_order"], strict=True
    ):
        expected = (origin + (x - 460) * 0.05 * axes[0] + (y - 60) * 0.05 * axes[2])[
            [0, 2]
        ]
        point = np.array(mark["original_world"])
        after = s * point @ R + t
        results.append(
            {
                "name": mark["name"],
                "map_width_error_m": float(np.linalg.norm(point[[0, 2]] - expected)),
                "five_control_error_m": float(np.linalg.norm(after[[0, 2]] - expected)),
            }
        )
    edges = labels["independent_horizontal_stair_contour"]

    def width(a, b):
        return float(np.linalg.norm(np.array(edges[a]) - edges[b]) * 0.05)

    result = {
        "source_sha256": digest(ROOT / "ortho2017.tif"),
        "marks": results,
        "geographic_fit_sha256": digest(HERE / "geographic-fit.json"),
        "plan_widths_m": {
            "outer_bend_pair": width("outer_left", "outer_right"),
            "straight_front_edge": width("straight_left", "straight_right"),
        },
    }
    write(HERE / "2017-grade.json", result)
    print(
        result["plan_widths_m"],
        {
            k: float(np.mean([q[k] for q in results]))
            for k in ("map_width_error_m", "five_control_error_m")
        },
    )


if __name__ == "__main__":
    run()
