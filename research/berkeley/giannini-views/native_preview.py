"""Pack the verified, texture-free Giannini mesh into a local Studio edit-mode preview."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import trimesh
from fetch import ROOT, digest

from scripts.preview_south_hall import folder, put, put_bytes
from worldblox.grid import METERS_PER_STUD

HERE = Path(__file__).resolve().parent


def run():
    place = ROOT / "studio-preview"
    place.mkdir(exist_ok=True)
    asset = ROOT / "giannini-entrance-studio.glb"
    seal = json.loads((HERE / "studio-surface.json").read_bytes())["sha256"]
    if digest(asset) != seal:
        raise ValueError("Studio asset differs from grade")
    scene = trimesh.load(asset, force="scene", process=False)
    doc = ET.Element("roblox", version="4")
    data = folder(
        folder(doc, "ServerStorage", "ServerStorage"), "Folder", "GianniniPreview"
    )
    parts = []
    for name in sorted(scene.graph.nodes_geometry):
        transform, key = scene.graph[name]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        # Recenter each source mesh in studs before using native EditableMesh units.
        center = mesh.bounds.mean(axis=0) / METERS_PER_STUD
        pos = (mesh.vertices / METERS_PER_STUD - center).astype("<f4")
        if len(pos) > 65535:
            raise ValueError("Preview index overflow")
        sides = mesh.faces.astype("<u2")
        put_bytes(data, name, pos.tobytes() + sides.tobytes())
        parts.append(
            {
                "name": name,
                "center": center.tolist(),
                "vertices": len(pos),
                "faces": len(sides),
            }
        )
    put(
        data,
        "manifest",
        json.dumps(
            {
                "source": seal,
                "parts": parts,
                "bounds": (scene.bounds / METERS_PER_STUD).tolist(),
            }
        ),
    )
    target = place / "Giannini Hall - Worldblox.rbxlx"
    if target.with_suffix(".rbxlx.lock").exists():
        raise ValueError("Preview already open in Studio")
    ET.ElementTree(doc).write(target, encoding="utf-8", xml_declaration=True)
    print(target)


if __name__ == "__main__":
    run()
