"""Filter existing frame strips by independent source camera count and repeated observed geometry."""

import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from mullions import SOURCE_TO_GLTF


def peers(a, b):
    av = np.array(a["corners_m"])
    bv = np.array(b["corners_m"])
    direction = np.array(a["plane_normal"])
    return (
        abs(np.dot(direction, b["plane_normal"])) >= np.cos(np.deg2rad(10))
        and abs((av.mean(0) - bv.mean(0)) @ direction) <= 0.7
        and min(a["width_m"], b["width_m"]) >= 0.75 * max(a["width_m"], b["width_m"])
        and min(a["height_m"], b["height_m"])
        >= 0.75 * max(a["height_m"], b["height_m"])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bars", "parents", "output", "mesh"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--repeated", action="store_true")
    args = p.parse_args()
    records = json.loads(args.bars.read_bytes())
    parents = {
        r["source_index"]: r for r in json.loads(args.parents.read_bytes())["openings"]
    }
    scene = trimesh.Scene()
    result = []
    for r in records:
        source = r["source_window"]
        kept = []
        for strip in r["stripes"]:
            if len(set(strip["initial_views"])) < 3:
                continue
            other = []
            for test in records:
                k = test["source_window"]
                if k == source or not peers(parents[source], parents[k]):
                    continue
                if any(
                    s["axis"] == strip["axis"] and abs(s["t"] - strip["t"]) <= 0.04
                    for s in test["stripes"]
                ):
                    other.append(k)
            if args.repeated and len(other) < 2:
                continue
            strip = dict(strip, other_observed_instances=other)
            i = len(kept)
            kept.append(strip)
            q = np.array(strip["corners_m"]) @ SOURCE_TO_GLTF.T
            m = trimesh.Trimesh(q, [[0, 1, 2], [0, 2, 3]], process=False)
            m.visual = trimesh.visual.texture.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(doubleSided=True)
            )
            name = f"window_{source}_strip_{i}"
            scene.add_geometry(m, node_name=name, geom_name=name)
        result.append({"source_window": source, "stripes": kept})
    if scene.geometry:
        args.mesh.write_bytes(scene.export(file_type="glb"))
    args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
