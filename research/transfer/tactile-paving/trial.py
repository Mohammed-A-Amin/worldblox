"""Export one tile of inferred tactile panels on explicitly tagged outdoor curb approaches."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _outdoor


def approaches(folder, grid):
    urls = json.loads((folder / "sources.json").read_bytes())["map"]["responses_sha256"]
    elements = {}
    for url, digest in urls.items():
        raw = (Path(".cache/osm") / (sha256(url.encode()).hexdigest()[:24] + ".json")).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Source mismatch: {url}")
        elements.update({(e["type"], e["id"]): e for e in json.loads(raw)["elements"]})
    out = defaultdict(list)
    for (kind, _), way in elements.items():
        tags = way.get("tags", {})
        if kind != "way" or tags.get("footway") != "crossing" or not _outdoor(tags):
            continue
        for end, other in ((0, 1), (-1, -2)):
            node, neighbor = [elements["node", way["nodes"][i]] for i in (end, other)]
            tags = node.get("tags", {})
            if tags.get("tactile_paving") != "yes" or tags.get("kerb") not in ("flush", "lowered") or not _outdoor(tags):
                continue
            anchor, roadway = [np.array(grid.project(p["lon"], p["lat"])) for p in (node, neighbor)]
            away = anchor - roadway
            length = np.linalg.norm(away)
            if length >= 0.6:
                out[node["id"]].append((anchor, away / length))
    # A shared node with multiple crossing directions has ambiguous placement.
    return {k: v[0] for k, v in out.items() if len(v) == 1}


def compiled_paving(scene):
    meshes = []
    for name in scene.graph.nodes_geometry:
        if not any(f"_{kind}_" in name for kind in ("concrete", "pavers", "asphalt", "brick")):
            continue
        transform, key = scene.graph[name]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


def section_mesh(center, across, away, uv_center, profile, width, depth):
    a, b, h = profile
    u0, v0 = uv_center
    joint = .001 if width == .3 else 0
    base = trimesh.creation.box(extents=(width - joint, .006, depth - joint))
    base.apply_translation([u0, -.001, v0])
    dome = trimesh.creation.revolve([[0, .002], [.012, .002], [.006, .007], [0, .007]], sections=8)
    dome.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    parts = [base]
    for i in range(round(width / .06)):
        u = u0 + (i + .5 - round(width / .06) / 2) * .06
        for j in range(round(depth / .06)):
            v = v0 + (j + .5 - round(depth / .06) / 2) * .06
            cap = dome.copy()
            cap.apply_translation([u, 0, v])
            parts.append(cap)
    mesh = trimesh.util.concatenate(parts)
    u, y, v = mesh.vertices.T.copy()
    mesh.vertices = np.column_stack((
        center[0] + across[0]*u + away[0]*v,
        h + a*u + b*v + y,
        center[1] + across[1]*u + away[1]*v,
    ))
    if np.linalg.det(np.column_stack((across, away))) < 0:
        mesh.invert()
    return mesh


def panel(anchor, away, pavement, segmented):
    across = np.array([-away[1], away[0]])
    center = anchor + .31 * away
    uv = np.array([(u, v) for v in np.linspace(-.3, .3, 11) for u in np.linspace(-.60, .60, 21)])
    xy = center + np.outer(uv[:, 0], across) + np.outer(uv[:, 1], away)
    observed = mesh_heights(pavement, xy)
    if not np.isfinite(observed).all():
        return "incomplete paved support"
    design = np.column_stack((uv, np.ones(len(uv))))
    if segmented:
        width, depth = .3, .3
        tile_centers = [(u, v) for u in (-.45, -.15, .15, .45) for v in (-.15, .15)]
    else:
        width, depth = 1.2, .6
        tile_centers = [(0, 0)]
    fits = []
    errors = []
    predictions = np.full((len(tile_centers), len(uv)), np.nan)
    for i, mid in enumerate(tile_centers):
        delta = np.abs(uv - mid)
        mask = (delta[:, 0] <= width/2 + 1e-9) & (delta[:, 1] <= depth/2 + 1e-9)
        profile = np.linalg.lstsq(design[mask], observed[mask], rcond=None)[0]
        predicted = design[mask] @ profile
        error = np.max(np.abs(observed[mask] - predicted))
        if error > .0015:
            return "nonplanar paved support"
        if np.hypot(*profile[:2]) > .12:
            return "support grade above 12 percent"
        fits.append(profile)
        predictions[i, mask] = predicted
        errors.append(error)
    seam = float(np.max(np.nanmax(predictions, axis=0) - np.nanmin(predictions, axis=0)))
    if seam > .0015:
        return "discontinuous section junction"
    pieces = [section_mesh(center, across, away, mid, profile, width, depth)
              for mid, profile in zip(tile_centers, fits)]
    mesh = trimesh.util.concatenate(pieces)
    mesh.visual.face_colors = [164, 139, 83, 255]
    return mesh, center, float(max(errors)), float(observed[len(uv) // 2]), seam


def run(folder, dest, segmented=False):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    sites = approaches(folder, grid)
    groups = {}
    for tile in grid.tiles():
        w, n, e, s = tile.bounds
        groups[tile.key] = {k: v for k, v in sites.items() if w+3 < v[0][0] < e-3 and n+3 < v[0][1] < s-3}
    tile_key = max(groups, key=lambda k: len(groups[k]))
    tile = next(t for t in manifest["tiles"] if t["id"] == tile_key)
    before, after = dest / "before", dest / "after"
    for path in (before, after):
        path.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / tile["glb"], before / "campus.glb")
    scene = trimesh.load(before / "campus.glb", process=False)
    pavement = compiled_paving(scene)
    offset = np.array(tile["bounds_east_south_m"][:2])
    rows = []
    rejected = Counter()
    for k, (anchor, away) in sorted(groups[tile_key].items()):
        result = panel(anchor - offset, away, pavement, segmented)
        if isinstance(result, str):
            rejected[result] += 1
        else:
            mesh, center, error, h, seam = result
            name = f"warning_panel_{k}"
            scene.add_geometry(mesh, node_name=name, geom_name=name)
            rows.append(dict(node=k, center=center.tolist(), direction=away.tolist(), fit_error_m=error, maximum_section_seam_m=seam, h=h))
    summary = dict(tile=tile_key, source_tile_sha256=tile["sha256"], eligible_inner_tile_nodes=len(groups[tile_key]), retained=len(rows), rejected=dict(rejected), rows=rows)
    if not rows:
        print(json.dumps(summary, indent=2))
        return
    scene.export(after / "campus.glb")
    reloaded = trimesh.load(after / "campus.glb", process=False)
    for row in rows:
        mesh = reloaded.geometry[f"warning_panel_{row['node']}"]
        direction, center = np.array(row["direction"]), np.array(row["center"])
        across = np.array([-direction[1], direction[0]])
        probes = [center + u*across + v*direction for u in np.arange(20)*.06-.57 for v in np.arange(10)*.06-.27]
        probes = np.asarray(probes)
        rise = mesh_heights(mesh, probes) - mesh_heights(pavement, probes)
        if not np.isfinite(rise).all():
            raise ValueError("Dome readback missed")
        row["dome_height_range_above_paving_m"] = [float(rise.min()), float(rise.max())]
    r = rows[0]
    x,z = r["center"]
    dx,dz = r["direction"]
    h = r["h"]
    (after/"cameras.json").write_text(json.dumps([dict(eye=[x+dx*1.6,h+1.58,z+dz*1.6], target=[x,h,z])]))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--segmented", action="store_true", help="Fit eight separate inferred 30 cm square pavers")
    args = parser.parse_args()
    run(args.source, args.dest, args.segmented)
