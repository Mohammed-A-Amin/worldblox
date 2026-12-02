"""Pack two sealed toe-placed native GLBs into a local-only, equal-scale Studio preview."""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

from scripts.preview_south_hall import folder, put, put_bytes
from worldblox.grid import METERS_PER_STUD

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build/giannini-portal"
PLACE = BUILD / "studio-comparison" / "Giannini Hall - Portal and stereo.rbxlx"
SPACING_M = 30.0


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def unit(v):
    return v / np.linalg.norm(v)


def pack(place=PLACE):
    if Path(str(place) + ".lock").exists():
        raise ValueError("The local comparison is open. Use its existing window.")
    places = read(HERE / "construction.json")
    old = HERE.parent / "giannini-views"
    orig = read(old / "construction.json")
    fit = read(old / "toe-fit.json")
    sight = (
        np.asarray(places["front_axes_local"])
        @ np.asarray(orig["world_axes"])
        @ np.asarray(fit["world_refit_rotation"])
    )
    facing = unit(sight[2] * [1, 0, 1])
    right = unit(np.cross([0, 1, 0], facing))
    if right @ sight[0] <= 0:
        raise ValueError("Screen handedness differs from the source")
    models = [
        (
            "portal",
            "Assisted portal",
            BUILD / "giannini-portal-studio.glb",
            places["exports"]["studio"],
            0,
        ),
        (
            "stereo",
            "Automatic stereo",
            ROOT / "build/giannini-views/giannini-entrance-studio.glb",
            read(old / "studio-surface.json")["sha256"],
            SPACING_M,
        ),
    ]
    doc = ET.Element("roblox", version="4")
    data = folder(
        folder(doc, "ServerStorage", "ServerStorage"), "Folder", "GianniniComparison"
    )
    manifest = {
        "meters_per_stud": METERS_PER_STUD,
        "spacing_m": SPACING_M,
        "front": facing.tolist(),
        "right": right.tolist(),
        "models": [],
    }
    world = []
    for key, label, path, sha, offset in models:
        if digest(path) != sha:
            raise ValueError("Changed source " + key)
        scene = trimesh.load(path, force="scene", process=False)
        pieces = []
        points = []
        for i, name in enumerate(sorted(scene.graph.nodes_geometry)):
            tf, geom = scene.graph[name]
            g = scene.geometry[geom].copy()
            g.apply_transform(tf)
            if len(g.vertices) > 65535 or len(g.faces) > 20000:
                raise ValueError("Native limits " + name)
            pts = g.vertices / METERS_PER_STUD
            center = (pts.max(axis=0) + pts.min(axis=0)) * 0.5
            local = (pts - center).astype("<f4")
            faces = np.asarray(g.faces, dtype="<u2")
            token = f"{key}-{i:02d}"
            put_bytes(data, token, local.tobytes() + faces.tobytes())
            display = pts + right * offset / METERS_PER_STUD
            points.append(display)
            if key == "stereo":
                color = [186, 184, 175]
            elif "observed-frame-lines" in name:
                color = [116, 130, 124]
            elif name.endswith("back"):
                color = [75, 89, 88]
            else:
                color = [192, 187, 173]
            pieces.append(
                {
                    "key": token,
                    "name": name,
                    "color": color,
                    "vertices": len(local),
                    "faces": len(faces),
                    "center": (center + right * offset / METERS_PER_STUD).tolist(),
                    "size": (pts.max(axis=0) - pts.min(axis=0)).tolist(),
                }
            )
        pts = np.concatenate(points)
        world.append(pts)
        bounds = np.stack([pts.min(axis=0), pts.max(axis=0)])
        # Use actual wall-parallel halfspans for the label, independent of the world-axis AABB.
        lateral = (np.max(pts @ right) + np.min(pts @ right)) * 0.5
        labelpos = (
            right * lateral
            + [0.0, pts[:, 1].max() + 4.5, 0.0]
            + facing * (np.max(pts @ facing) + 1.0)
        )
        manifest["models"].append(
            {
                "key": key,
                "label": label,
                "source": sha,
                "offset_studs": (right * offset / METERS_PER_STUD).tolist(),
                "bounds": bounds.tolist(),
                "label_position": labelpos.tolist(),
                "parts": pieces,
                "triangles": sum(p["faces"] for p in pieces),
            }
        )
    positions = np.concatenate(
        world + [np.asarray([m["label_position"] for m in manifest["models"]])]
    )
    basis = np.array([right, [0, 1, 0], facing])
    q = positions @ basis.T
    low, high = q.min(axis=0), q.max(axis=0)
    manifest["camera"] = {
        "target": (((low + high) * 0.5) @ basis).tolist(),
        "half_extent": ((high - low) * 0.5).tolist(),
    }
    put(data, "manifest", json.dumps(manifest, separators=(",", ":")))
    place.parent.mkdir(exist_ok=True, parents=True)
    ET.ElementTree(doc).write(place, encoding="utf-8", xml_declaration=True)
    return manifest


if __name__ == "__main__":
    pack()
    print(PLACE)
