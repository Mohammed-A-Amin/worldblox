"""Read the leaf trials back and grade the original packed route floor."""

from pathlib import Path
import json
import sys

import numpy as np
import trimesh

from leaf_experiment import ROOT, SOURCE, TREES, named_mesh
from native_esplanade_trees import MEASURED_FRAME, route_clearance
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map

sys.path.append(str(ROOT.parent / "48"))
from prototype import decode


tree_source = trimesh.load_scene(SOURCE, process=False)
context = trimesh.load_scene(ROOT / "lobes.glb", process=False)
receipt = json.loads((ROOT / "leaf-trial.json").read_text())
_, scenery, _ = load_map(Grid(), Path(".cache/osm"), building_passages=True)
branches = [named_mesh(tree_source, f"r02_c05_branches_{tree}") for tree in TREES]
old = [named_mesh(tree_source, f"r02_c05_foliage_{tree}") for tree in TREES]
controls = {}
for name, artifact in receipt["native"].items():
    candidate = decode(ROOT / artifact["path"], np.zeros(3), lambda item: item["doubleSided"])
    compared = []
    for prior, tree in zip(old, TREES, strict=True):
        mesh = candidate[f"r02_c05_foliage_{tree}"]
        drift = float(np.max(np.abs(prior.bounds-mesh.bounds)))
        if drift > 1e-5 or len(mesh.faces) != len(prior.faces):
            raise ValueError(f"Native readback changed leaf shape budget or bounds for {tree}")
        compared.append(dict(tree=tree, bounds_drift_m=drift, triangles=len(mesh.faces)))
    coverage = list(candidate.values())
    # Thin leaves use two-sided surface appearance. Include both directions of
    # approach in vertical clearance rays without modifying the packaged meshes.
    flipped = [mesh.copy() for mesh in coverage]
    for mesh in flipped:
        mesh.invert()
    clearance = route_clearance(context, scenery, np.asarray(MEASURED_FRAME), [*old,*branches],
                               [*coverage,*flipped,*branches])
    controls[name] = dict(readback=compared, route=clearance)
write_json(ROOT / "leaf-native-verification.json", controls)
print(controls, flush=True)
