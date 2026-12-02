"""Export the landmark roof and grade exactly the prior benchmark's frozen positions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.south_hall_roof import CENTER, build_south_hall_roof


def standalone_roof(cache, output):
    grid = Grid()
    buildings, _, _ = load_map(grid, cache / "osm")
    foot = next(p for fid, p, _ in buildings if fid == "w24024509")
    meshes, metadata = build_south_hall_roof(grid, foot)
    x, z = grid.project(*CENTER)
    origin = np.array([x, 94, z])
    scene = trimesh.Scene()
    for name, mesh in meshes:
        mesh.apply_translation(-origin)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    asset = output / "south-hall-roof.glb"
    asset.write_bytes(scene.export(file_type="glb"))
    return asset, origin, metadata


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path(".cache"))
    cli.add_argument(
        "--building",
        type=Path,
        help="Grade the exact released assembly using its sibling manifest",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = (
        Path(__file__).resolve().parents[1]
        / "ground-roof-evaluation"
        / "paired-samples.csv"
    )
    ref = np.loadtxt(reference, delimiter=",", skiprows=1)
    if args.building:
        asset = args.building
        manifest = json.loads((asset.parent / "manifest.json").read_text())
        if (
            hashlib.sha256(asset.read_bytes()).hexdigest()
            != manifest["assembly_sha256"]
        ):
            raise ValueError("Building digest differs from its manifest")
        origin, metadata = (
            np.array(manifest["origin_east_up_south_m"]),
            manifest["roof"],
        )
    else:
        asset, origin, metadata = standalone_roof(args.cache, args.out)
    scene = trimesh.load_scene(asset, process=False)
    scene.delete_geometry(
        [name for name in scene.geometry if not name.startswith("roof_")]
    )
    if not scene.geometry:
        raise ValueError("Export contains no named roof meshes")
    mesh = scene.to_mesh()
    mesh.apply_translation(origin)
    candidate = mesh_heights(mesh, ref[:, :2])
    mask = np.isfinite(candidate) & np.isfinite(ref[:, 4]) & np.isfinite(ref[:, 3])
    results = {}
    for name, height in [
        ("campus", ref[:, 3]),
        ("roofer", ref[:, 4]),
        ("landmark", candidate),
    ]:
        error = np.abs(height[mask] - ref[mask, 2])
        results[name] = {
            "all_hits": int(np.isfinite(height).sum()),
            "median_m": float(np.median(error)),
            "p90_m": float(np.quantile(error, 0.90)),
            "mean_absolute_m": float(np.mean(error)),
        }
    grade = {
        "frozen_reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "glb_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "origin_east_up_south_m": origin.tolist(),
        "eligible_points": len(ref),
        "paired_points": int(mask.sum()),
        "on_common_hits": results,
        "geometry": metadata,
    }
    np.savetxt(
        args.out / "samples.csv",
        np.column_stack((ref, candidate)),
        fmt="%.6f",
        delimiter=",",
        header="east_m,south_m,earlier_surface_aligned_m,worldblox_m,roofer_m,landmark_m",
        comments="",
    )
    (args.out / "grade.json").write_text(json.dumps(grade, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
