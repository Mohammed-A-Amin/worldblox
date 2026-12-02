"""Probe IFC-to-week-30 scan support under a fixed millimetre-frame hypothesis."""

import argparse
import hashlib
import json
from pathlib import Path

import laspy
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from worldblox.export import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    folder = args.directory
    receipt = json.loads((folder / "exterior.json").read_text())
    scene = trimesh.load(folder / "exterior.glb", force="scene", process=False)
    with (folder / "week30.las").open("rb") as stream:
        scan_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if scan_hash != "1e28e3115941206a693fb0fbdc2f7cb397feb9bde024e6c8c6c8eed58bcf7faa":
        raise ValueError("The scan differs from the publisher's week-30 LAS")
    scan = laspy.read(folder / "week30.las")
    # The LAS contains no CRS or linear unit. This explicit hypothesis has no fitted translation, rotation or ICP.
    tree = cKDTree(scan.xyz / 1000)
    origin = receipt["origin_project_xyz_m"]
    report = {
        "scan_points": len(scan.points),
        "las_crs": scan.header.parse_crs() and scan.header.parse_crs().to_string(),
        "las_sha256": scan_hash,
        "glb_sha256": receipt["sha256"],
        "sampling_points_per_class": 10000,
        "assumed_m_per_las_unit": 0.001,
        "construction_stage": "week 30",
        "groups": {},
    }
    for kind in ("Wall", "Window", "Door", "Railing"):
        meshes = [
            scene.geometry[scene.graph[n][1]]
            for n in sorted(scene.graph.nodes_geometry)
            if n.startswith(kind + "_")
        ]
        mesh = trimesh.util.concatenate(meshes)
        # Equal-area sampling measures a physical area fraction. Internal faces of compounds and unbuilt surfaces lower support.
        xyz, _ = trimesh.sample.sample_surface(mesh, 10000, seed=404)
        xyz = xyz[:, [0, 2, 1]] * [1, -1, 1] + origin
        by_offset = {}
        for x, y in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)):
            dist = tree.query(xyz + [x, y, 0])[0]
            by_offset[f"{x},{y}"] = {
                "within_0.20m": float(np.mean(dist <= 0.20)),
                "within_0.50m": float(np.mean(dist <= 0.50)),
                "median_nearest_point_m": float(np.median(dist)),
            }
        report["groups"][kind] = by_offset
    write_json(folder / "scan-check.json", report)


if __name__ == "__main__":
    main()
