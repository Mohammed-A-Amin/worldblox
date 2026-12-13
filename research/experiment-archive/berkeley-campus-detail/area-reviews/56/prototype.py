"""Offline native v2 Bancroft mesh delta. Run from the repository root."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import trimesh
import shapely

from benchmark_native import geometry_columns, load_place, once, read
from worldblox.architectural_materials import metric_uv
from worldblox.experiment import mesh_heights

ROOT = Path("build/berkeley-campus-detail")
OUT = ROOT / "area-reviews/56"
AREA = ROOT / "area-reviews/28"
PILOT = ROOT / "ground-facade-pilot"
V2 = ROOT / "ground-photo-campus-v2"
EDGE = read(Path("build/wall-observability/edges.json"))["features"]["w24024508-e0001"]
ORIGIN = np.array(read(AREA / "roof-patch.json")["assembled_origin_east_up_south_m"])
AXIS, OUTWARD = np.array(EDGE["axis"]), np.array(EDGE["outward"])
START = np.array(EDGE["start"]) - ORIGIN[[0, 2]]
LENGTH = EDGE["length_m"]
CORNICE = 105.756
ATTIC_BASE = 106.48
EAVE = 108.76
OUTER_DROP, INNER_DROP, ATTIC, TIE = -.55, -.96, -1.91, -3.50
SCOPE = (4.373, 43.31)
WALL, CLAY, MEMBRANE, GRANITE, COLLISION = (
    "mesh_02703", "mesh_02704", "mesh_02705", "mesh_02708", "mesh_00119"
)


def section(vertices):
    xy = vertices[..., [0, 2]] - START
    return np.stack((xy @ AXIS, xy @ OUTWARD, vertices[..., 1] + ORIGIN[1]), axis=-1)


def assembled(section_xyz):
    s, d, h = np.moveaxis(section_xyz, -1, 0)
    xy = START + s[..., None] * AXIS + d[..., None] * OUTWARD
    return np.stack((xy[..., 0], h - ORIGIN[1], xy[..., 1]), axis=-1)


def clip(polygon, signed):
    """Clip vertex rows, interpolating UVs with positions."""
    if len(polygon) == 0:
        return polygon
    side = signed(polygon)
    result = []
    for i in range(len(polygon)):
        j = i - 1
        if (side[i] >= 0) != (side[j] >= 0):
            u = side[j] / (side[j] - side[i])
            result.append(polygon[j] + u * (polygon[i] - polygon[j]))
        if side[i] >= 0:
            result.append(polygon[i])
    return np.array(result).reshape(-1, polygon.shape[-1])


def band(p, lo, hi):
    return clip(clip(p, lambda q: q[:, 1] - lo), lambda q: hi - q[:, 1])


def triangulate(polygon):
    for i in range(1, len(polygon) - 1):
        tri = polygon[[0, i, i+1]]
        if np.linalg.norm(np.cross(tri[1, :3] - tri[0, :3], tri[2, :3] - tri[0, :3])) > 1e-8:
            yield tri


def shelf(d):
    return np.interp(d, [INNER_DROP, OUTER_DROP], [ATTIC_BASE, CORNICE])


def rise(d):
    return np.clip((ATTIC - d) / (ATTIC - TIE), 0, 1)


def transition(d, old):
    weight = rise(d)
    return EAVE + weight * (old - EAVE)


def finish(rows, material=None):
    array = np.array(rows)
    verts = assembled(array[:, :, :3]).reshape(-1, 3)
    m = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), process=False)
    if isinstance(material, str):
        return metric_uv(m, material, facade_detail=material == "granite")
    if material is not None:
        m.visual = trimesh.visual.TextureVisuals(uv=array[:, :, 3:5].reshape(-1, 2), material=material)
    return m


def walls(rows):
    retained, revised, indices = [], [], []
    for i, tri in enumerate(rows):
        s, d, y = tri[:, :3].T
        front = (abs(d) < .009).all()
        end = (abs(s) < .12).all() or (abs(s - LENGTH) < .12).all()
        if (not (front or end)) or max(d) <= TIE or max(y) <= CORNICE:
            retained.append(tri)
            continue
        indices.append(i)
        if front:
            revised.extend(triangulate(clip(tri, lambda p: CORNICE - p[:, 2])))
            continue
        revised.extend(triangulate(clip(tri, lambda p: TIE - p[:, 1])))
        for lo, hi in [(TIE, ATTIC), (ATTIC, INNER_DROP), (INNER_DROP, OUTER_DROP), (OUTER_DROP, 1.)]:
            def ceiling(p):
                d = p[:, 1]
                return transition(d, 111.07) if hi == ATTIC else shelf(d)
            revised.extend(triangulate(clip(band(tri, lo, hi), lambda p: ceiling(p) - p[:, 2])))
    return retained, revised, indices


def attic(rows):
    retained, revised, indices = [], [], []
    for i, tri in enumerate(rows):
        if 140 <= i < 148:
            indices.append(i)
        elif tri[:, 2].max() > EAVE or tri[:, 2].min() < ATTIC_BASE:
            indices.append(i)
            p = clip(clip(tri, lambda q: EAVE - q[:, 2]), lambda q: q[:, 2] - ATTIC_BASE)
            revised.extend(triangulate(p))
        else:
            retained.append(tri)
    return retained, revised, indices


def roof(rows, is_roof):
    untouched, inner, stone, tile, indices = [], [], [], [], []
    for i, tri in enumerate(rows):
        if not is_roof[i] or tri[:, 1].max() <= TIE:
            untouched.append(tri)
            continue
        assert tri[:, 0].min() > -.15 and tri[:, 0].max() < LENGTH + .15
        indices.append(i)
        inner.extend(triangulate(clip(tri, lambda q: TIE - q[:, 1])))
        p = band(tri, TIE, ATTIC)
        if len(p):
            p[:, 2] = transition(p[:, 1], p[:, 2])
            tile.extend(triangulate(p))
        for lo, hi in [(ATTIC, INNER_DROP), (INNER_DROP, OUTER_DROP), (OUTER_DROP, 1.)]:
            p = band(tri, lo, hi)
            if len(p):
                p[:, 2] = shelf(p[:, 1])
                stone.extend(triangulate(p))
    return untouched, inner, stone, tile, indices


def end_station(d, far):
    # Exact plan lines from the frozen v2 collision wall vertices.
    a, b = RETURN_LINES[far]
    return np.interp(d, [a[1], b[1]], [a[0], b[0]])


def closure(s0, s1):
    a, b = end_station(ATTIC, 0) if s0 is None else s0, end_station(ATTIC, 1) if s1 is None else s1
    quad = np.array([[a, ATTIC, ATTIC_BASE], [a, ATTIC, EAVE],
                     [b, ATTIC, EAVE], [b, ATTIC, ATTIC_BASE]])
    return list(triangulate(quad))


def end_infill(rows):
    """Fill only the generic upper opening remnants in the reshaped end walls."""
    patches = []
    for far in range(2):
        station = LENGTH if far else 0.
        existing = [p[:, [1, 2]] for p in rows if (abs(p[:, 0] - station) < .12).all()
                    and p[:, 1].max() > TIE and p[:, 2].max() > CORNICE]
        existing = shapely.union_all(shapely.polygons(np.asarray(existing)))
        for endpoints in [
            [(TIE, CORNICE), (TIE, 111.07), (ATTIC, EAVE), (ATTIC, CORNICE)],
            [(ATTIC, CORNICE), (ATTIC, ATTIC_BASE), (INNER_DROP, ATTIC_BASE), (OUTER_DROP, CORNICE)],
        ]:
            hole = shapely.Polygon(endpoints).difference(existing)
            for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(hole)):
                d, y = np.asarray(shapely.geometry.polygon.orient(triangle).exterior.coords)[:3].T
                pts = np.array([[end_station(x, far), x, h] for x, h in zip(d, y)])
                patches.append(pts if far else pts[::-1])
    return patches


def edit_modules(scene, module_ids):
    """Drop obsolete east facade modules and retain the return strip behind the tie."""
    retained = {}
    for module_id in sorted(module_ids & set(scene.graph.nodes_geometry)):
        matrix, kit = scene.graph[module_id]
        mesh = scene.geometry[kit]
        section_points = section(trimesh.transform_points(mesh.vertices, matrix))[mesh.faces]
        scene.graph.transforms.remove_node(module_id)
        if module_id == "cornice-w24024508-0-1-0":
            rows = np.concatenate((section_points, mesh.visual.uv[mesh.faces]), axis=2)
            clipped = [piece for row in rows
                       for piece in triangulate(clip(row, lambda q: TIE - q[:, 1]))]
            retained["east_eave_south_cornice_tail"] = finish(clipped, mesh.visual.material)
        else:
            assert section_points[:, :, 1].min() > TIE
    return retained


def main():
    global RETURN_LINES
    meta, recipe, blobs, _, _ = load_place(once(V2))
    reference = trimesh.load_scene(PILOT / "matched-v2/Bancroft east.glb", process=False)
    entries = {e["key"]: e for e in meta["meshes"]}
    native, visual, manifest, payload = {}, {}, {}, {}
    for k in [WALL, CLAY, MEMBRANE, GRANITE, COLLISION]:
        e = entries[k]
        p, _, uv, *_ = geometry_columns(e, blobs[k])
        v = (p.astype(float) + e["center"]) * meta["metersPerStud"]
        if k != COLLISION:
            np.testing.assert_allclose(v, reference.geometry[k].triangles, atol=0.00001)
        uv = uv.astype(float).copy()
        uv[:, :, 1] = 1 - uv[:, :, 1]
        native[k] = np.concatenate((section(v), uv), axis=2)
    RETURN_LINES = np.array([native[COLLISION][52, [1, 0], :2], native[COLLISION][48, [0, 1], :2]])
    assert len(native[GRANITE]) == 562
    S0, S1 = np.quantile(native[GRANITE][140:148, :, 0], [0, 1])
    assert np.allclose([S0, S1], SCOPE, atol=.001)
    module_ids = {f"cornice-w24024508-0-0-{i}" for i in range(8)}
    module_ids.update(f"facade-w24024508-0-0-{i}-4" for i in [0, 14, 15, 16, 17])
    module_ids.update(["facade-w24024508-0-19-8-4", "facade-w24024508-0-1-0-4", "cornice-w24024508-0-1-0"])
    assert module_ids <= {row["id"] for row in recipe["modules"]}
    assert module_ids <= set(reference.graph.nodes_geometry)
    stone, tile = [], []
    for k in [CLAY, MEMBRANE, WALL, GRANITE, COLLISION]:
        rows = native[k]
        if k in [CLAY, MEMBRANE]:
            a, b, shelf_rows, tile_rows, changed = roof(rows, np.ones(len(rows), bool))
            stone.extend(shelf_rows)
            tile.extend(tile_rows)
        elif k == WALL:
            a, b, changed = walls(rows)
            returns = end_infill(a + b)
        elif k == GRANITE:
            a, b, changed = attic(rows)
        else:
            base = 76
            assert len(rows) - base == 4541
            a, b, changed = walls(rows[:base])
            mask = np.arange(len(rows)) >= base
            ra, rb, gs, gt, ri = roof(rows, mask)
            a.extend(ra[base:])
            b.extend(rb + gs + gt)
            b.extend([np.pad(p, ((0, 0), (0, 2))) for p in closure(None, None)])
            changed.extend(ri)
        manifest[k] = {"node": entries[k]["node"], "chunk": entries[k]["chunk"],
                       "source_faces": len(rows), "remove_faces_zero_based": changed,
                       "source_payload_sha256": sha256(blobs[k]).hexdigest(), "replacement_faces": len(b)}
        payload[k + "_positions_m"] = assembled(np.asarray(b)[:, :, :3])
        payload[k + "_native_uv"] = np.asarray(b)[:, :, 3:5] * [1, -1] + [0, 1]
        material = reference.geometry[k].visual.material if k != COLLISION else None
        visual[k] = finish(a + b, material)
    stone = [p[:, :3] for p in stone] + closure(None, S0) + closure(S1, None) + returns
    visual["east_eave_granite"] = finish(stone, "granite")
    visual["east_eave_clay_tile"] = finish(np.asarray(tile)[:, :, :3], "clay_tile")
    visual.update(edit_modules(reference, module_ids))
    for k in ["east_eave_granite", "east_eave_clay_tile", "east_eave_south_cornice_tail"]:
        m = visual[k]
        payload[k + "_positions_m"] = m.triangles
        payload[k + "_native_uv"] = m.visual.uv[m.faces] * [1, -1] + [0, 1]

    edit = trimesh.Scene()
    for k, m in visual.items():
        edit.add_geometry(m, node_name=k, geom_name=k)
    edit.export(OUT / "bancroft-native-nodes.glb")
    np.savez_compressed(OUT / "native-face-delta.npz", **payload)
    (OUT / "native-face-delta.json").write_text(json.dumps({
        "origin_east_up_south_m": ORIGIN.tolist(), "meters_per_stud": meta["metersPerStud"],
        "nodes": manifest, "new_materials": {"east_eave_granite": "granite/detail", "east_eave_clay_tile": "clay_tile",
                                            "east_eave_south_cornice_tail": "original Kit-SillBand"},
        "remove_module_instances": sorted(module_ids),
        "attic_scope_stations_m": [S0, S1],
    }, indent=2) + "\n")

    for shot in ["Bancroft east", "Library oblique"]:
        scene = trimesh.load_scene(PILOT / "matched-v2" / (shot + ".glb"), process=False)
        before = {k: m.triangles.copy() for k, m in scene.geometry.items() if k not in visual}
        edit_modules(scene, module_ids)
        for k, m in visual.items():
            if k == COLLISION:
                continue
            if k in scene.geometry:
                scene.geometry[k] = m
            else:
                scene.add_geometry(m, node_name=k, geom_name=k)
        dest = OUT / "matched"
        dest.mkdir(exist_ok=True)
        scene.export(dest / (shot + ".glb"))
        (dest / (shot + ".json")).write_bytes((PILOT / "matched-v2" / (shot + ".json")).read_bytes())
        restored = trimesh.load_scene(dest / (shot + ".glb"), process=False)
        for k, tris in before.items():
            np.testing.assert_array_equal(restored.geometry[k].triangles, tris)


if __name__ == "__main__":
    main()
