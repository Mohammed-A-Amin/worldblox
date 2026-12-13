import json
from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, once, read
from build_pilot import package
from ground_photo_gate import apply_ground_photo_gate
from worldblox.export import write_json

root = Path("build/berkeley-campus-detail")
output = root / "ground-landmark-photos/gate-globes"
refined = root / "refined"
candidate = runpy.run_path(str(output / "candidate.py"))
survey = Path("build/sather-gate-survey")
report = read(refined / "Generation evidence.json")
gate = report["campus_refinement"]["sather_gate"]
node = gate["node"]
origin = np.asarray(read(refined / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
old_native = once(refined)
before_triangles, before_colors = candidate["selected_geometry"](old_native, node)[node]
scene = trimesh.Scene()
scene.add_geometry(candidate["triangle_mesh"](before_triangles, before_colors), geom_name=node, node_name=node)
try:
    apply_ground_photo_gate(scene, gate, survey, origin + np.array([0, 1, 0]))
except ValueError as exc:
    assert "verified host" in str(exc), exc
else:
    raise AssertionError("The production helper accepted the wrong origin")
assert set(scene.graph.nodes_geometry) == {node}
grade = apply_ground_photo_gate(scene, gate, survey, origin)
artifacts = {part: scene.geometry[scene.graph[part][1]] for part in scene.graph.nodes_geometry}
source_sha = report["studio_places"][0]["sha256"]
view = {"id": "Sather Gate", "eye": [0, 10, 0], "target": [0, 10, 1]}
native = package(
    scene, "Sather Gate production photo lanterns", output, {}, [], [view], source_sha, walkable_nodes=[node]
)
packed = candidate["selected_geometry"](native, node)
xml = children_by_name(ET.parse(native).getroot())
payload = children_by_name(children_by_name(xml["ReplicatedStorage"])["WorldbloxPreview"])
packed_meta = json.loads(payload["manifest"].findtext("Properties/string[@name='Value']"))
walkable = [mesh["node"] for mesh in packed_meta["meshes"] if mesh["walkable"]]
assert walkable == [node], walkable
assert sorted(packed) == sorted(artifacts)
for name, (xyz, colors) in packed.items():
    mesh = artifacts[name]
    np.testing.assert_allclose(xyz, mesh.triangles, rtol=0, atol=3e-6)
    np.testing.assert_array_equal(colors, mesh.visual.vertex_colors[mesh.faces])
original = candidate["selected_geometry"](output / "Sather Gate photo-fitted central lanterns.rbxlx", node)
for name, (xyz, colors) in original.items():
    np.testing.assert_allclose(xyz, packed[name][0], rtol=0, atol=3e-6)
    np.testing.assert_array_equal(colors, packed[name][1])
# Exercise the same entry point on the live, unquantized source. Seating only
# changes the bottom vertex ring and the packed-input check covers that region.
live, _, _, _ = runpy.run_path("research/transfer/mapped-gates/reconstruct.py")["reconstruct"](survey, shared=True)
live.apply_translation(-origin)
live_scene = trimesh.Scene()
live_scene.add_geometry(live, geom_name=node, node_name=node)
live_grade = apply_ground_photo_gate(live_scene, gate, survey, origin)
assert live_grade["fixture_nodes"] == grade["fixture_nodes"]
assert live_grade["independent_survey"]["after"]["within_25cm"] == 9
write_json(output / "compiler-readback.json", {
    "readback": "Five native gate parts checked for exact triangle colors and sub-3-micron coordinates",
    "walkable_nodes": walkable, "wrong_origin_rejected_without_mutation": True,
    "native_source_sha256": source_sha, "native_package": str(native), "decoded_source": str(old_native),
    "packed_grade": grade, "live_unquantized_reconstruction_grade": live_grade,
})
print(json.dumps({"native": str(native), "walkable": walkable, "independent_survey": grade["independent_survey"]}))
