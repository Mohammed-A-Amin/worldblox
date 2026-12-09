"""Check a ground-photo facade in the actual packed campus mesh."""

import argparse
from pathlib import Path

import numpy as np

from audit_native_walls import native_walls, read_manifest
from benchmark_native import once, read
from ground_photo_facades import BANCROFT, recorded_geometry
from worldblox.export import write_json


def first_depth(mesh, frame, stations_heights):
    eyes = frame.position(stations_heights, 2.)
    heading = np.array([-frame.outward[0], 0., -frame.outward[1]])
    hits, indices, _ = mesh.ray.intersects_location(
        eyes, np.broadcast_to(heading, eyes.shape).copy(), multiple_hits=False,
    )
    depths = np.full(len(eyes), np.nan)
    depths[indices] = frame.project(hits)[:, 2]
    return depths


def photograph_holdout():
    # Select two framing bays in the contractor's ground photograph and use
    # the intermediate windows, sill and threshold as held-out correspondences.
    x_fit = np.polyfit([84, 696], [527, 887], 1)
    y_fit = np.polyfit([47, 354], [417, 600], 1)
    pairs_x = [(187,587),(290,647),(394,707),(495,767),(596,827),(303,650),(387,704)]
    pairs_y = [(144,475),(198,506),(353,600)]
    errors = [abs(np.polyval(x_fit, a)-b) for a,b in pairs_x]
    errors.extend(abs(np.polyval(y_fit, a)-b) for a,b in pairs_y)
    return {
        "source": "https://www.bciconcrete.com/project/uc-berkeley-doe-library/",
        "source_image_sha256": "ac9748dba47ea6531092957256a020ea47aa89f189ca7112e4e67f216e07123c",
        "observations": len(errors),
        "mean_primary_image_error_px": float(np.mean(errors)),
        "max_primary_image_error_px": float(np.max(errors)),
        "note": "Affine alignment on shared photo controls. Tests agreement across views, not absolute survey accuracy.",
    }


def grade(before, after, observations):
    feature = read(BANCROFT)["feature"]
    receipt = read(after/"Generation evidence.json")
    records = [row for row in receipt["campus_refinement"]["ground_photo_facades"] if row["feature"] == feature]
    if not records:
        raise ValueError("Photo facade is missing from the build receipt")
    data = records[0]
    manifest = read_manifest(after)
    stock = read_manifest(before)
    origin_key = "assembled_origin_east_up_south_m"
    for key in (origin_key, "meters_per_stud", "bounds_wsen"):
        if manifest[key] != stock[key]:
            raise ValueError(f"Comparison changes the geographic frame: {key}")
    origin = np.array(manifest[origin_key])
    scale = manifest["meters_per_stud"]
    edge = read(observations/"edges.json")["features"][data["edge"]]
    frame, scope, _, _ = recorded_geometry(data, edge, origin)
    before_mesh, _ = native_walls(once(before), {feature}, origin, scale)
    after_mesh, _ = native_walls(once(after), {feature}, origin, scale)
    results = dict(feature=feature, second_ground_photo=photograph_holdout())
    centers = []
    targets = []
    for row in records:
        for index, (s0, y0, s1, y1) in enumerate(row["opening_bounds_station_elevation_m"]):
            centers.append([s0 + .45*(s1-s0), y0 + .37*(y1-y0) - origin[1]])
            targets.append(row["wall_depth_m"] - (.28 if index >= row["window_count"] else .20))
    for name, buildings in (("before", before_mesh), ("after", after_mesh)):
        mesh = buildings[feature].apply_translation(-origin)
        depths = first_depth(mesh, frame, centers)
        errors = abs(depths - targets)
        target_hits = np.isfinite(errors)
        results[name] = dict(photo_opening_probes=len(centers), hit_count=int(target_hits.sum()),
                             within_3cm_of_opening_back=int((errors < .03).sum()),
                             opening_back_mean_depth_error_m=float(errors[target_hits].mean()))
    if results["after"]["within_3cm_of_opening_back"] != len(centers):
        raise ValueError("Packed facade obscures or drops a recorded opening")
    results["readback"] = "Front-to-back rays test the shipped openings against the fitted model. Depths are modeled."
    with np.load(observations/"evaluation_only_lidar.npz") as held:
        s, d, y, _, _, _ = held[data["edge"]].T
        s0, y0, s1, y1 = scope.bounds
        selected = ((s > s0+.10) & (s < s1-.10) & (y-origin[1] > y0+.4) & (y-origin[1] < y1-.2)
                    & (d > -1.19) & (d < -.48))
        observed = np.column_stack((s[selected], y[selected]-origin[1]))
        results["held_out_wall_scan"] = dict(eligible=len(observed))
        if len(observed):
            for name, buildings in (("before", before_mesh), ("after", after_mesh)):
                errors = abs(first_depth(buildings[feature], frame, observed) - d[selected])
                results["held_out_wall_scan"][name] = dict(
                    hits=int(np.isfinite(errors).sum()), mean_m=float(np.nanmean(errors)),
                )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "observations", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    write_json(args.output, grade(args.before, args.after, args.observations))
