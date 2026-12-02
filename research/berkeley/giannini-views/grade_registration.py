"""Compare both geographic attachments on the very same measured world sites."""

import argparse

import numpy as np
import trimesh
from grade import airborne, intersect, statistics
from reconstruct import CAMPUS, HERE, ROOT, digest, read, write


def run(include_toe=False):
    reg = read(HERE / "construction.json")
    geo = read(HERE / "geographic-fit.json")
    if geo["previous"] != digest(HERE / "construction.json"):
        raise ValueError("Changed base registration")
    basis = np.array(reg["world_axes"])
    campus_origin = np.array(
        read(CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    candidates = [("width_control", reg, ""), ("ground_controls", geo, "-anchored")]
    if include_toe:
        candidates.append(
            ("stereo_controls", read(HERE / "toe-fit.json"), "-stereo-controls")
        )
    result = {}
    for label in ("primary_lidar", "evaluation_only_lidar"):
        sites = airborne(label, reg)
        modes = {}
        audit = {}
        for mode, receipt, suffix in candidates:
            for method in ("map-flat", "support-flat", "native-relief"):
                p = ROOT / (method + suffix + ".glb")
                if digest(p) != receipt["exports"][method]:
                    raise ValueError("Changed sealed candidate")
                mesh = trimesh.load(p, force="scene").to_geometry()
                triangles = (
                    mesh.triangles + campus_origin - reg["world_origin"]
                ) @ basis.T
                hits, conflicts = intersect(triangles, sites[:, :2])
                key = f"{mode}_{method}"
                modes[key] = hits
                audit[key] = dict(
                    statistics(sites[:, 2], hits), ambiguous=int(conflicts)
                )
        overlap = np.logical_and.reduce(
            [np.isfinite(modes[f"{mode}_native-relief"]) for mode, _, _ in candidates]
        )
        audit["common_relief"] = {
            method: statistics(sites[overlap, 2], hits[overlap])
            for method, hits in modes.items()
        }
        result[label] = audit
    write(
        HERE / ("toe-grade.json" if include_toe else "geographic-grade.json"),
        {
            "seal": digest(
                HERE / ("toe-fit.json" if include_toe else "geographic-fit.json")
            ),
            "results": result,
        },
    )
    for label, d in result.items():
        print(
            label,
            [
                (k, v["covered"], v["within_25cm"], v["mae_covered_m"])
                for k, v in d.items()
                if k.endswith("native-relief")
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-toe", action="store_true")
    run(parser.parse_args().include_toe)
