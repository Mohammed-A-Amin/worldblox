"""Make and grade a provisional raised connector envelope against native P516."""
import json
import mmap

import numpy as np
import trimesh

from inspect_area import NATIVE, OUT, digest, heights, read, triangles


def main():
    evidence = read(OUT / "readback.json")
    transform = evidence["transform"]
    origin = np.asarray(transform["assembled_origin_absolute_m"])
    scale = transform["meters_per_stud"]
    place = next(NATIVE.glob("Roblox Studio/**/*.rbxlx"))
    native = {entry["key"]: entry for entry in read(place.with_name("conversion.json"))["meshes"]}
    parts = evidence["buildings"]["w109969437"]
    collision = next(entry for entry in parts if entry["node"].startswith("Collision-"))
    with place.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as payload:
        before = triangles(payload, native[collision["key"]], scale, origin)
    roof = before[:, :, 1].max()
    envelope_thickness = 4.0  # Demonstration assumption; survey the soffit before integrating.
    after = before.copy()
    after[:, :, 1][before[:, :, 1] < roof - 0.01] = roof - envelope_thickness
    vertices = (after - origin).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3))
    trimesh.repair.fix_normals(mesh)
    assert mesh.is_watertight and mesh.is_volume
    assert np.array_equal(before[:, :, (0, 2)], after[:, :, (0, 2)])
    path = OUT / "w109969437-raised-envelope-preview.glb"
    mesh.export(path)
    delivered = trimesh.load(path, force="mesh", process=False)
    delivered_triangles = delivered.triangles + origin
    samples = evidence["bridge_vertical_probes"]
    points = [sample["east_south_m"] for sample in samples]
    measured = heights(delivered_triangles, points)
    assert all(values and sample[collision["node"]] and sample["terrain_m"] is not None
               for values, sample in zip(measured, samples))
    top_error = max(abs(max(values) - max(sample[collision["node"]]))
                    for values, sample in zip(measured, samples))
    assert top_error < 0.001
    before_clearance = [min(sample[collision["node"]]) - sample["terrain_m"] for sample in samples]
    after_clearance = [min(values) - sample["terrain_m"] for values, sample in zip(measured, samples)]
    assert max(before_clearance) < 0 and min(after_clearance) > 2.1
    report = dict(feature_id="w109969437", tile_id="r03_c02", candidate_sha256=digest(path),
                  source_sha256=evidence["source_hashes"][str(place)], coordinate_transform=transform,
                  glb_space="assembled metres", source_proxy_key=collision["key"],
                  baseline_nodes=[part["node"] for part in parts],
                  assumed_envelope_thickness_m=envelope_thickness,
                  roof_absolute_m=roof, soffit_absolute_m=roof-envelope_thickness,
                  samples=len(samples), sample_spacing_m=0.2, footprint_inset_m=0.15,
                  unchanged_plan_vertices=True, max_paired_roof_difference_m=top_error,
                  baseline_ground_to_soffit_range_m=[min(before_clearance),max(before_clearance)],
                  preview_ground_to_soffit_range_m=[min(after_clearance),max(after_clearance)],
                  watertight=True,
                  integration_status="Diagnostic envelope only. Require surveyed/photo-registered soffit and re-grade shell, modules and collision together.")
    (OUT / "connector-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
