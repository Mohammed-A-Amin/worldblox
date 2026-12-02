"""Check every pre-existing assembled mesh after introducing the trial surface layer."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import trimesh


def inventory(folder):
    scene = trimesh.load(folder / "campus.glb", force="scene", process=False)
    hashes = Counter()
    extra = 0
    for n in scene.graph.nodes_geometry:
        if "_retained_soil_" in n:
            extra += 1
            continue
        tf, k = scene.graph[n]
        m = scene.geometry[k]
        h = sha256(tf.tobytes())
        h.update(m.vertices.tobytes())
        h.update(m.faces.tobytes())
        hashes[h.hexdigest()] += 1
    return hashes, extra


control, _ = inventory(Path("build/global-feature-inventory/berkeley"))
trial, extra = inventory(Path("build/retaining-wall-profile/breakline"))
report = {
    "original_meshes": control.total(),
    "identical_geometry_and_transform": (control & trial).total(),
    "trial_surface_meshes": extra,
    "other_new_or_changed": (trial - control).total(),
}
print(report)
Path(__file__).with_name("mesh-preservation.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
