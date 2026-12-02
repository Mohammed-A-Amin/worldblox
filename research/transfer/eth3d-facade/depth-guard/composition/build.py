"""Replay the frozen surface pipeline with the independently sealed F41 opening geometry."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = Path("build/eth3d-facade/depth-guard/composition").resolve()
BASE = Path("build/facade-view-coverage").resolve()
METHOD = "hierarchy_clean"
K = ("a-16", "a-17")
sys.path.insert(0, str(HERE.parents[2] / "facade-view-coverage"))
import clean_edges
import fill
import relief
import simplify
from experiment import read, write_json
from grade_relief import digest


def fingerprint(scene, key):
    matrix, geometry = scene.graph[key]
    m = scene.geometry[geometry]
    world = trimesh.transform_points(m.vertices, matrix).astype("<f8")
    payload = hashlib.sha256(
        world.tobytes() + np.asarray(m.faces, dtype="<i8").tobytes()
    )
    material = m.visual.material
    mat = {
        "name": material.name,
        "doubleSided": bool(material.doubleSided),
        "roughness": material.roughnessFactor,
        "metallic": material.metallicFactor,
        "color": np.asarray(material.baseColorFactor).tolist(),
    }
    return {
        "geometry_sha256": payload.hexdigest(),
        "faces": len(m.faces),
        "transform": np.asarray(matrix).tolist(),
        "material": mat,
    }


def scene_asset(folder):
    m = read(folder / "manifest.json")
    asset = folder / m["assets"][METHOD]
    assert digest(asset) == m["sha256"][METHOD]
    scene = trimesh.load(asset, force="scene", process=False)
    return m, scene, asset


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    f41 = read(HERE.parent / "seal.json")
    provenance = {}
    for group in ("a", "b"):
        corrected = ROOT.parent / f"{group}-correct.json"
        old = BASE / f"survey-facade-{group}-local.json"
        old_geom = read(old)
        new = read(corrected)
        assert len(old_geom["openings"]) == len(new["openings"])
        arm = f41["groups"][group]["arms"]["correct"]
        assert (
            digest(corrected) == arm["json_sha256"]
            and digest(corrected.with_suffix(".glb")) == arm["mesh_sha256"]
        )
        diffs = [
            f"{group}-{i}"
            for i, (a, b) in enumerate(
                zip(old_geom["openings"], new["openings"], strict=True)
            )
            if a != b
        ]
        assert diffs == (list(K) if group == "a" else [])
        provenance[group] = {
            "f36_input_sha256": digest(old),
            "f41_input_sha256": digest(corrected),
            "changed": diffs,
        }
        link = ROOT / f"survey-facade-{group}-local.json"
        if not link.exists():
            link.symlink_to(corrected)
        assert digest(link) == digest(corrected)
    pkg = ROOT / "meshopt-tool"
    if not pkg.exists():
        pkg.symlink_to(BASE / "meshopt-tool", target_is_directory=True)
    for m in (relief, fill, simplify, clean_edges):
        m.OUT = ROOT
    relief.build("facade")
    simplify.simplify("facade")
    fill.construct("facade")
    simplify.simplify("facade", hierarchy=True)
    clean_edges.clean("facade")
    old, oldscene, oldpath = scene_asset(BASE / "final-surface/facade")
    new, newscene, newpath = scene_asset(ROOT / "final-surface/facade")
    assert set(oldscene.graph.nodes_geometry) == set(newscene.graph.nodes_geometry)
    fprints = {}
    unchanged = []
    for key in sorted(oldscene.graph.nodes_geometry):
        a, b = fingerprint(oldscene, key), fingerprint(newscene, key)
        fprints[key] = {"before": a, "after": b}
        if a == b:
            unchanged.append(key)
    assert set(fprints) - set(unchanged) == set(K)
    seal = {
        "protocol_sha256": digest(HERE / "PROTOCOL.md"),
        "opening_provenance": provenance,
        "f40_original_sha256": digest(oldpath),
        "composition_sha256": digest(newpath),
        "source_station_sha256": new["source_sha256"],
        "unchanged_nodes": unchanged,
        "nodes": fprints,
    }
    assert new["source_sha256"] == old["source_sha256"]
    write_json(HERE / "seal.json", seal)
    print("Unchanged nodes", len(unchanged), "changed", K, flush=True)


if __name__ == "__main__":
    main()
