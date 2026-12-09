"""Measure P476 east-frontage transfer against native geometry and the older LiDAR flight."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import trimesh

from audit_native_walls import native_walls, once, read, read_manifest, streamed_values, wall_errors
from native_art_practice import EDGE, FEATURE, SOURCE_HASH, add_art_practice
from worldblox.export import write_json
from worldblox.studio_preview import pack_compiled_region


def grade(build, source, observations, output):
    manifest = read_manifest(build)
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    scale = manifest["meters_per_stud"]
    place = once(build)
    feature, = (f for f in manifest["features"] if f["id"] == FEATURE)
    baseline = native_walls(place, {FEATURE}, origin, scale, include_roofs=True)[0][FEATURE]
    shell = native_walls(place, {FEATURE}, origin, scale, include_modules=False)[0][FEATURE]
    shell.apply_translation(-origin)
    scene = trimesh.Scene()
    scene.add_geometry(shell, node_name=f'{feature["owner"]}_{FEATURE}_0_0_0_building')
    receipt = add_art_practice(scene, manifest, source, observations)
    overlay = trimesh.Scene()
    for entry in receipt["mesh_nodes"]:
        node = entry["node"]
        pose, key = scene.graph[node]
        overlay.add_geometry(scene.geometry[key], node_name=node, geom_name=node, transform=pose)
    destination = output / "Art Practice east facade overlay.rbxlx"
    native = pack_compiled_region(overlay, destination, receipt["source_sha256"])
    packed = native_walls(destination, {FEATURE}, origin, scale, include_modules=False)[0][FEATURE]
    if len(packed.faces) != sum(entry["triangles"] for entry in receipt["mesh_nodes"]):
        raise ValueError("Native payload changed the measured facade face count")
    candidate = trimesh.util.concatenate([baseline, packed])
    receipt["existing_native"], receipt["with_native_overlay"] = compare_models(baseline, candidate, observations)
    receipt["native_mesh_parts"] = len(native["meshes"])
    receipt["overlay_place"] = str(destination)
    receipt["evaluation"] = "Candidate adds only source overlay to existing native facade, before procedural-module suppression."
    write_json(output / "geometry-receipt.json", receipt)
    print(receipt["existing_native"], receipt["with_native_overlay"], flush=True)


def held_controls(observations):
    inventory = read(observations / "edges.json")
    held_path = observations / "evaluation_only_lidar.npz"
    with held_path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != inventory["flights"]["evaluation_only_lidar"]["cropped_sha256"]:
            raise ValueError("Held flight does not match the edge inventory")
    edge = inventory["features"][EDGE]
    u, n, a = map(np.asarray, (edge["axis"], edge["outward"], edge["start"]))
    with np.load(held_path, allow_pickle=False) as points:
        station, depth, elevation, cls, first, last = points[EDGE].T
    clean = (cls == 6) | ((cls == 1) & (first == 1) & (last == 1))
    wall = clean & (station >= 2) & (station <= 38) & (depth > -.35) & (depth < .65) & (elevation >= 97.8) & (elevation <= 110.9)
    for y in (102.25, 103.42):
        wall &= abs(elevation - y) > .40
    eave = clean & (station >= 2) & (station <= 38) & (depth > .25) & (depth < 2.1) & (abs(elevation - 111.52) < .35)
    xy = a + station[:, None] * u
    eyes = xy[wall] + 3 * n
    rays = np.c_[eyes[:, 0], elevation[wall], eyes[:, 1]], np.tile([-n[0], 0, -n[1]], (len(eyes), 1)), depth[wall], a, n
    roof = xy[eave] + depth[eave, None] * n
    controls = np.c_[roof[:, 0], elevation[eave], roof[:, 1]]
    return rays, controls


def compare_models(baseline, candidate, observations):
    rays, controls = held_controls(observations)
    errors = [wall_errors(model, rays) for model in (baseline, candidate)]
    common = np.isfinite(errors).all(axis=0)
    if not common.any():
        raise ValueError("No common wall hit among the frozen Art Practice returns")
    metrics = []
    for model, error in zip((baseline, candidate), errors, strict=True):
        eave_errors = trimesh.proximity.closest_point(model, controls)[1]
        metrics.append(dict(wall_returns=len(error), wall_hits=int(np.isfinite(error).sum()),
                            paired_wall_returns=int(common.sum()), wall_mean_error_m=float(error[common].mean()),
                            eave_points=len(eave_errors), eave_mean_error_m=float(eave_errors.mean())))
    return metrics


def grade_delivered(build, candidate_build, observations, output):
    baseline_frame, candidate_frame = map(read_manifest, (build, candidate_build))
    frame_fields = ("bounds_wsen", "assembled_origin_east_up_south_m", "meters_per_stud")
    if any(baseline_frame[field] != candidate_frame[field] for field in frame_fields):
        raise ValueError("Art Practice comparison requires identical metric frames")
    origin = np.asarray(candidate_frame["assembled_origin_east_up_south_m"])
    scale = candidate_frame["meters_per_stud"]
    places = tuple(map(once, (build, candidate_build)))
    candidate_evidence = read(candidate_build / "Generation evidence.json")
    frontage = candidate_evidence["campus_refinement"]["art_practice"]
    expected = {item["node"]: item["triangles"] for item in frontage["mesh_nodes"]}
    if frontage["source_sha256"] != SOURCE_HASH or len(expected) != 2:
        raise ValueError("Art Practice evidence uses a different measured frontage")
    [(_, packed)] = streamed_values(places[1], {"manifest"})
    metadata = json.loads(packed)
    shipped = {name: sum(x["faces"] for x in metadata["meshes"] if x["node"] == name) for name in expected}
    if shipped != expected:
        raise ValueError(f"The emitted place changed the Art Practice mesh inventory: {shipped}")
    baseline, candidate = [native_walls(path, {FEATURE}, origin, scale, include_roofs=True)[0][FEATURE]
                           for path in places]
    before, after = compare_models(baseline, candidate, observations)
    result = dict(feature=FEATURE, edge=EDGE, before_place=str(places[0]), emitted_place=str(places[1]),
                  emitted_frontage_triangles=shipped, baseline=before, delivered=after)
    write_json(output / "emitted-art-practice-grade.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("source", type=Path, help="P476 overlay source or second native build with --delivered")
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delivered", action="store_true", help="Compare two already-emitted native places")
    args = parser.parse_args()
    run = grade_delivered if args.delivered else grade
    run(args.build, args.source, args.observations, args.output)
