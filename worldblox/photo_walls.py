"""Rectify hand-marked photo quadrilaterals and mount them on matching building walls.

Each entry names the mapped building(s), the compass direction the wall faces, the
four photo corners (top-left, top-right, bottom-right, bottom-left, in pixels) and
the fraction of the building height those corners span. The rest of the wall keeps
its procedural facade.
"""

import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from PIL import Image, ImageDraw
from shapely.geometry.polygon import orient

STANDOFF_M = 0.35
MAX_PIXELS = 1024


def _homography(size, quad):
    """Coefficients mapping output pixels to photo pixels, as PIL expects."""
    width, height = size
    rows, values = [], []
    for (x, y), (u, v) in zip(((0, 0), (width, 0), (width, height), (0, height)), quad):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        values += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(values, float))


def _wall(footprints, azimuth):
    """Longest outline edge facing the requested compass bearing, as viewer's left and right ends."""
    outline = shapely.union_all(footprints).buffer(0.3, join_style="mitre").buffer(-0.3, join_style="mitre")
    if outline.geom_type != "Polygon":
        outline = max(outline.geoms, key=lambda p: p.area)
    ring = np.array(orient(outline.simplify(1.2)).exterior.coords)
    target = np.radians(azimuth)
    best = None
    for a, b in zip(ring, ring[1:]):
        edge = b - a
        length = np.linalg.norm(edge)
        normal = np.array([edge[1], -edge[0]]) / length  # outward for a counter-clockwise ring
        # x is east and z is south, so north is -z.
        facing = np.cos(np.arctan2(normal[0], -normal[1]) - target)
        score = length * max(0.0, facing) ** 4
        if best is None or score > best[0]:
            best = score, a, b, normal
    _, a, b, normal = best
    right = np.array([normal[1], -normal[0]])  # viewer faces -normal
    left_end, right_end = sorted((a, b), key=lambda p: p @ right)
    return left_end, right_end, normal


def mount(spec_path, scene, buildings, origin, placed):
    """Add textured wall panels to the scene and drop the guessed pieces they cover."""
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    footprints = {fid: polygon for fid, polygon, _ in buildings}
    photos, report = {}, []
    for number, entry in enumerate(spec["walls"]):
        ids = [i for i in entry["buildings"] if i in footprints]
        nodes = [n for n in scene.graph.nodes_geometry
                 for i in ids if f"_{i.replace(':', '_')}_" in n and "_building" in n]
        if not ids or not nodes:
            report.append(dict(name=entry["name"], status="building not in this selection"))
            continue
        heights = []
        for node in nodes:
            transform, key = scene.graph[node]
            heights.append(trimesh.transform_points(scene.geometry[key].vertices, transform)[:, 1])
        heights = np.concatenate(heights)
        base, top = heights.min(), heights.max()
        left, right, normal = _wall([footprints[i] for i in ids], entry["azimuth"])
        left = left - origin[[0, 2]]
        right = right - origin[[0, 2]]
        length = float(np.linalg.norm(right - left))
        low = base + entry["v0"] * (top - base)
        high = base + entry["v1"] * (top - base)

        path = spec_path.parent / entry["photo"]
        if path not in photos:
            photos[path] = Image.open(path).convert("RGB")
        photo = photos[path].copy()
        # Paint over listed occluders with a colour sampled from the same wall.
        for patch in entry.get("patches", ()):
            ImageDraw.Draw(photo).polygon([tuple(p) for p in patch["polygon"]],
                                          fill=photo.getpixel(tuple(patch["sample"])))
        scale = min(8.0, MAX_PIXELS / length, MAX_PIXELS / (high - low))
        size = (max(8, int(length * scale)), max(8, int((high - low) * scale)))
        flat = photo.transform(size, Image.Transform.PERSPECTIVE,
                               _homography(size, entry["quad"]), Image.Resampling.BICUBIC)

        shift = normal * STANDOFF_M
        corners = np.array([[*(left + shift), 0], [*(right + shift), 0]])
        vertices = np.array([
            [corners[0, 0], low, corners[0, 1]], [corners[1, 0], low, corners[1, 1]],
            [corners[1, 0], high, corners[1, 1]], [corners[0, 0], high, corners[0, 1]],
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        outward = np.array([normal[0], 0, normal[1]])
        if np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]) @ outward < 0:
            faces = faces[:, ::-1]
        material = trimesh.visual.material.PBRMaterial(
            name=f"photo_wall_{number:02}", baseColorTexture=flat, metallicFactor=0.0, roughnessFactor=0.85)
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        mesh.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]], material=material)
        name = f"photo-wall-{number:02}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)

        along = (right - left) / length
        kept = []
        for item in placed:
            x, y, z = item["xyz"]
            offset = np.array([x, z]) - left
            covered = (-0.5 <= offset @ along <= length + 0.5 and abs(offset @ normal) < 1.6
                       and low - 1.0 <= y <= high + 0.5)
            if not covered:
                kept.append(item)
        report.append(dict(name=entry["name"], status="mounted", width_m=round(length, 1),
                           from_m=round(float(low - base), 1), to_m=round(float(high - base), 1),
                           guessed_pieces_removed=len(placed) - len(kept)))
        placed = kept
        preview = spec_path.parent / "rectified"
        preview.mkdir(exist_ok=True)
        flat.save(preview / f"{number:02}.jpg", quality=90)
    return placed, report
