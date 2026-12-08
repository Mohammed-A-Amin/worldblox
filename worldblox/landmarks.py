"""Give buildings their own curtain wall on every side, by name or by height.

Each entry holds the glass and frame colours, floor height, bay width and optional
solid columns of one building. The textures are drawn here from those numbers.
"""

from hashlib import sha256

import numpy as np
import shapely
import trimesh
from PIL import Image
from shapely.geometry.polygon import orient
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

PIXELS = 384
ROWS = 4
LOBBY_M = 4.6
SIGN_PERIOD_M = 11.0
LOBBY = dict(glass=[46, 56, 62], frame=[176, 170, 158], band=0.12, mullion=0.05, floor_m=LOBBY_M, bay_m=2.8)


def _material(name, style, rows=ROWS):
    columns = style.get("columns", "gggg")
    rng = np.random.default_rng(sum(name.encode()))
    y, x = np.indices((PIXELS, PIXELS))
    u = x / PIXELS * len(columns)
    v = y / PIXELS * rows
    column, row = u.astype(int), v.astype(int)
    # Neighbouring panes differ slightly, with a soft sky gradient down each one.
    tone = rng.uniform(-9, 9, (rows, len(columns)))[row, column] + (0.5 - v % 1) * 14
    color = np.array(style["glass"], float) + tone[..., None]
    roughness = np.full(u.shape, 0.16)
    metal = np.full(u.shape, 0.35)

    solid = np.array([c == "s" for c in columns])[column]
    if solid.any():
        joints = (v % 0.5 < 0.025) | (u % 0.5 < 0.025)
        color[solid] = style["wall"]
        color[solid & joints] -= 18
        roughness[solid], metal[solid] = 0.8, 0.0

    frame = (v % 1 > 1 - style["band"]) | ((u % 1 < style["mullion"]) & ~solid)
    color[frame] = style["frame"]
    roughness[frame], metal[frame] = 0.55, 0.15

    image = lambda data: Image.fromarray(np.rint(np.clip(data, 0, 255)).astype("uint8"))
    return PBRMaterial(
        name=f"worldblox-landmark-{name}", baseColorTexture=image(color),
        metallicRoughnessTexture=image(np.dstack((np.ones_like(metal), roughness, metal)) * 255),
        roughnessFactor=1.0, metallicFactor=1.0, doubleSided=True,
    )


def _period(style, rows=ROWS):
    return len(style.get("columns", "gggg")) * style["bay_m"], rows * style["floor_m"]


def _signs():
    """A strip of coloured shop signs without any lettering."""
    rng = np.random.default_rng(41)
    colors = [(196, 62, 54), (42, 92, 170), (236, 232, 220), (230, 180, 48), (46, 132, 84), (52, 52, 58)]
    strip = np.full((64, 512, 3), (70, 70, 72), np.uint8)
    left, last = 0, None
    while left < 512:
        width = int(rng.integers(44, 100))
        pick = int(rng.choice([i for i in range(len(colors)) if i != last]))
        strip[6:58, left + 3:left + width - 3] = colors[pick]
        ink = (60, 60, 64) if pick in (2, 3) else (240, 240, 236)
        for x in range(left + 12, min(left + width - 14, 504), 11):
            strip[24:42, x:x + 7] = ink
        left, last = left + width, pick
    return PBRMaterial(name="worldblox-landmark-signs", baseColorTexture=Image.fromarray(strip),
                       roughnessFactor=0.7, metallicFactor=0.0, doubleSided=True)


def _shopfront():
    """Dark display windows below a band of signs."""
    signs = np.asarray(_signs().baseColorTexture)
    front = np.full((256, 512, 3), (48, 58, 64), np.uint8)
    front[:, ::64] = front[:, 1::64] = (170, 166, 156)
    front[8:72] = signs
    return PBRMaterial(name="worldblox-landmark-shops", baseColorTexture=Image.fromarray(front),
                       roughnessFactor=0.4, metallicFactor=0.1, doubleSided=True)


def _street_edges(footprint, everything, bounds):
    """Outline edges long enough to dress and not shared with a neighbour."""
    ring = np.array(orient(footprint.simplify(0.3)).exterior.coords)
    for start, end in zip(ring, ring[1:]):
        # Outlines can run past the map edge, where there is no wall to hang anything on.
        clipped = shapely.LineString([start, end]).intersection(bounds)
        if clipped.geom_type != "LineString" or clipped.is_empty:
            continue
        a, b = np.array(clipped.coords[0]), np.array(clipped.coords[-1])
        length = float(np.linalg.norm(b - a))
        if length < 3:
            continue
        along = (b - a) / length
        out = np.array([along[1], -along[0]])
        if not len(everything.query(shapely.Point(*((a + b) / 2 + out * 0.7)), predicate="intersects")):
            yield a, b, out, length


def _panel(scene, name, material, a, b, out, offset, bottom, top, repeats, origin, ground):
    ends = np.array([a, b]) + out * offset
    grade = np.asarray(ground(*ends.T), float) - origin[1]
    local = ends - origin[[0, 2]]
    vertices = np.array([[local[0, 0], grade[0] + bottom, local[0, 1]],
                         [local[1, 0], grade[1] + bottom, local[1, 1]],
                         [local[1, 0], grade[1] + top, local[1, 1]],
                         [local[0, 0], grade[0] + top, local[0, 1]]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    if np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]) @ [out[0], 0, out[1]] < 0:
        faces = faces[:, ::-1]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.visual = TextureVisuals(uv=[[0, 0], [repeats, 0], [repeats, 1], [0, 1]], material=material)
    scene.add_geometry(mesh, node_name=name, geom_name=name)


def plan_by_height(spec, walls, skip):
    """Choose a style for every other building from its measured height.

    Returns the textured entries and the low buildings that only get shop signs.
    """
    parts, heights = {}, {}
    for wall in walls:
        parent = wall["feature"].split(":")[0]
        parts.setdefault(parent, set()).add(wall["feature"])
        heights[parent] = max(heights.get(parent, 0.0), wall["roof_m"] - wall["grade_m"])
    skipped = {i.split(":")[0] for i in skip}
    tiers = sorted(spec["tiers"], key=lambda t: -t["min_m"])
    entries, low = [], []
    for parent in sorted(parts):
        if parent in skipped:
            continue
        tier = next((t for t in tiers if heights[parent] >= t["min_m"]), None)
        if tier is None:
            if heights[parent] < spec["signs_below_m"]:
                low.extend(sorted(parts[parent]))
            continue
        # Hash the identifier so a rebuild picks the same style.
        style = tier["styles"][int(sha256(parent.encode()).hexdigest()[:8], 16) % len(tier["styles"])]
        entries.append({**style, "ids": sorted(parts[parent]), "ground": tier["ground"]})
    return entries, low


def add_shop_signs(scene, ids, buildings, roads, origin, ground, bounds):
    """Hang a sign band over the ground floor of low buildings beside a street."""
    footprints = {fid: polygon for fid, polygon, _ in buildings}
    everything = shapely.STRtree(list(footprints.values()))
    streets = shapely.union_all([f.centerline for f in roads if f.kind == "road" and f.centerline is not None
                                 and f.tags.get("highway") not in {"footway", "path", "steps"}])
    shapely.prepare(streets)
    material, count = _signs(), 0
    for fid in ids:
        for a, b, out, length in _street_edges(footprints[fid], everything, bounds):
            if streets.distance(shapely.Point(*((a + b) / 2))) > 12:
                continue
            _panel(scene, f"shop-sign-{count:04}", material, a, b, out, 0.45, 3.0, 3.9,
                   length / SIGN_PERIOD_M, origin, ground)
            count += 1
    return count


def _nodes(scene, ids, suffix):
    return [n for n in scene.graph.nodes_geometry
            if n.endswith(suffix) and any(f"_{i.replace(':', '_')}_" in n for i in ids)]


def restyle(scene, spec, buildings, origin, ground, bounds):
    """Replace the wall finish of each listed building and add a glazed ground floor."""
    footprints = {fid: polygon for fid, polygon, _ in buildings}
    everything = shapely.STRtree(list(footprints.values()))
    lobby = _material("lobby", LOBBY, rows=1)
    shops = _shopfront()
    materials, report = {}, []
    for entry in spec["buildings"]:
        ids = [i for i in entry["ids"] if i in footprints]
        nodes = _nodes(scene, ids, "-wall-finish")
        if not nodes:
            report.append(dict(name=entry["name"], status="building not in this selection"))
            continue
        if entry["name"] not in materials:
            materials[entry["name"]] = _material(entry["name"], entry)
        material = materials[entry["name"]]
        base = min(float(scene.geometry[scene.graph[n][1]].bounds[0, 1] + scene.graph[n][0][1, 3]) for n in nodes)
        for node in nodes:
            transform, key = scene.graph[node]
            mesh = scene.geometry[key]
            points = trimesh.transform_points(mesh.vertices, transform)[mesh.faces]
            normals = trimesh.transformations.transform_points(mesh.face_normals, transform, translate=False)
            tangent = np.column_stack((-normals[:, 2], np.zeros(len(normals)), normals[:, 0]))
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-8)[:, None]
            uv = np.stack(((points * tangent[:, None, :]).sum(axis=2), points[:, :, 1] - base), axis=2)
            styled = trimesh.Trimesh(mesh.vertices[mesh.faces].reshape(-1, 3),
                                     np.arange(len(mesh.faces) * 3).reshape(-1, 3), process=False)
            styled.visual = TextureVisuals(uv=uv.reshape(-1, 2) / _period(entry), material=material)
            scene.geometry[key] = styled

        ground_floor = shops if entry.get("ground") == "shops" else lobby
        panels = 0
        for fid in ids:
            for a, b, out, length in _street_edges(footprints[fid], everything, bounds):
                width = SIGN_PERIOD_M if ground_floor is shops else _period(LOBBY, rows=1)[0]
                _panel(scene, f"landmark-lobby-{fid.replace(':', '_')}-{panels:02}", ground_floor,
                       a, b, out, 0.12, -0.3, LOBBY_M, length / width, origin, ground)
                panels += 1
        report.append(dict(name=entry["name"], status="styled", walls=len(nodes), lobby_panels=panels))
    return report
