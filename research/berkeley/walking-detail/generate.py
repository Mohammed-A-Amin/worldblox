"""Add estimated facade bays and mapped stair rails to a verified Worldblox assembly."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, Point

from worldblox.experiment import mesh_heights
from worldblox.export import add_local, store_glb, write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "south-hall"))
import itertools

from place_in_campus import copy_scene, read_glb, scene_signatures, sha, wire_glb


def boxes(centers, sizes, colors, axis, normal):
    """Emit independent closed rectangular solids in one vectorized mesh."""
    cube = trimesh.creation.box()
    centers = np.asarray(centers)
    local = cube.vertices[None] * np.asarray(sizes)[:, None, :]
    basis = [[axis[0], 0, axis[1]], [0, 1, 0], [normal[0], 0, normal[1]]]
    vertices = local @ basis + centers[:, None, :]
    faces = cube.faces if np.linalg.det(basis) > 0 else cube.faces[:, ::-1]
    faces = faces + np.arange(len(centers))[:, None, None] * len(cube.vertices)
    mesh = trimesh.Trimesh(vertices.reshape(-1, 3), faces.reshape(-1, 3), process=False)
    mesh.visual.vertex_colors = np.repeat(colors, len(cube.vertices), axis=0)
    return mesh


def facade(poly, levels, surround, survey, roof, shell=None, paths=None):
    runs = []
    count = 0
    ring = shapely.orient_polygons(poly).exterior
    grades = np.asarray(survey.ground(*np.array(ring.coords).T))
    base = np.median(grades)
    if shell is not None:
        # Use exposed perimeter roof elevations. A low annex is not the main block's eave.
        edge = np.asarray(ring.coords)
        lengths = np.linalg.norm(np.diff(edge, axis=0), axis=1)
        valid = lengths > 1
        delta = np.diff(edge, axis=0)[valid] / lengths[valid, None]
        inside = (edge[1:] + edge[:-1])[valid] * 0.5 + np.column_stack(
            (-delta[:, 1], delta[:, 0])
        ) * 0.22
        tops = mesh_heights(shell, inside) if len(inside) else np.array([])
        valid_tops = tops[np.isfinite(tops)]
        if not len(valid_tops):
            return runs, count
        main_height = np.quantile(valid_tops, 0.70) - base
        if levels == 0:
            levels = int(np.clip(round(main_height / 3.6), 1, 25))
        spacing = main_height / levels
    else:
        spacing = (roof - base) / levels
    if not 2.4 <= spacing <= 5.5:
        return runs, count
    for a, b in zip(np.array(ring.coords)[:-1], np.array(ring.coords)[1:]):
        length = np.linalg.norm(b - a)
        bays = int((length - 1) // 3.4)
        if bays < 1:
            continue
        axis = (b - a) / length
        normal = np.array([axis[1], -axis[0]])
        width = min(1.85, length / bays * 0.48)
        height = min(1.85, spacing * 0.55)
        centers, sizes, colors = [], [], []
        eaves = np.full(bays, roof)
        if shell is not None:
            probes = (
                a + ((np.arange(bays) + 0.5) / bays)[:, None] * (b - a) - normal * 0.2
            )
            eaves = np.min(
                np.stack(
                    [
                        mesh_heights(shell, probes + axis * offset)
                        for offset in (-width * 0.52, 0, width * 0.52)
                    ]
                ),
                axis=0,
            )
        for k in range(bays):
            p = a + (k + 0.5) / bays * (b - a)
            span = LineString([p - axis * width * 0.56, p + axis * width * 0.56])
            if surround.intersects(span.buffer(0.22)) or poly.intersects(
                Point(p + normal * 0.15)
            ):
                continue
            grade = float(survey.ground(*p))
            if not np.isfinite(eaves[k]):
                continue
            # Reserve the ground story at mapped approaches, including untyped entrances.
            first_floor = (
                0 if paths is not None and paths.query(span.buffer(3)).size == 0 else 1
            )
            for floor in range(first_floor, levels):
                y = base + (floor + 0.47) * spacing
                if y - height / 2 <= grade + 0.3 or y + height / 2 >= eaves[k] - 0.2:
                    continue
                # A raised frame gives real silhouettes without cutting an unmeasured hole.
                for x, dy, depth, w, h, d, color in [
                    (0, 0, 0.035, width, height, 0.06, (66, 87, 97, 255)),
                    (-width / 2, 0, 0.085, 0.085, height, 0.13, (156, 151, 140, 255)),
                    (width / 2, 0, 0.085, 0.085, height, 0.13, (156, 151, 140, 255)),
                    (
                        0,
                        height / 2,
                        0.085,
                        width + 0.085,
                        0.09,
                        0.13,
                        (156, 151, 140, 255),
                    ),
                    (
                        0,
                        -height / 2,
                        0.10,
                        width + 0.16,
                        0.11,
                        0.18,
                        (168, 162, 150, 255),
                    ),
                    (0, 0, 0.075, 0.045, height - 0.1, 0.05, (106, 109, 104, 255)),
                ]:
                    xy = p + axis * x + normal * depth
                    centers.append([xy[0], y + dy, xy[1]])
                    sizes.append([w, h, d])
                    colors.append(color)
                count += 1
        if centers:
            runs.append(boxes(centers, sizes, colors, axis, normal))
    return runs, count


def rails(feature, survey):
    tags = feature.tags
    if tags.get("indoor") == "yes" or tags.get("level", "0") != "0":
        return []
    sides = [s for s in ("left", "right") if tags.get("handrail:" + s) == "yes"]
    if not sides and tags.get("handrail") == "yes":
        sides = [s for s in ("right", "left") if tags.get("handrail:" + s) != "no"][:1]
    result = []
    line = feature.centerline
    width = feature.geometry.area / line.length
    for side in sides:
        # Coordinates have south-positive Z, reversing the usual left-hand offset.
        path = line.offset_curve(
            (1 if side == "right" else -1) * max(0, width / 2 - 0.12)
        )
        for part in shapely.get_parts(path):
            if part.length < 0.6:
                continue
            points = shapely.get_coordinates(shapely.segmentize(part, 1.6))
            stations = shapely.line_locate_point(line, shapely.points(points))
            middle = shapely.get_coordinates(
                shapely.line_interpolate_point(line, stations)
            )
            ground = survey.ground(*middle.T) + 0.20
            if not np.isfinite(ground).all():
                continue
            feet = np.column_stack([points[:, 0], ground - 0.12, points[:, 1]])
            tops = feet + [0, 1.02, 0]
            for a, b in [*itertools.pairwise(tops), *zip(feet, tops)]:
                if np.linalg.norm(b - a) < 0.01:
                    continue
                mesh = trimesh.creation.cylinder(
                    radius=0.035, sections=8, segment=[a, b]
                )
                mesh.visual.vertex_colors = [82, 88, 88, 255]
                result.append(mesh)
    return result


def main(source, output, local_eaves=False):
    if output.exists():
        raise ValueError("Choose a fresh output directory")
    manifest = json.loads((source / "manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"], tile_size=manifest["tile_size_m"])
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    features, scenery, inputs = load_map(grid, Path(".cache/osm"))
    sources = json.loads((source / "sources.json").read_text())
    if (
        inputs["responses_sha256"] != sources["map"]["responses_sha256"]
        or survey.provenance != sources["survey"]
    ):
        raise ValueError("Geometry and source snapshots must match")
    original = read_glb(source / manifest["assembly"], manifest["assembly_sha256"])
    scene = (
        trimesh.load(source / manifest["assembly"], force="scene", process=False)
        if local_eaves
        else None
    )
    shell_nodes = (
        {
            n[8 : -len("_0_0_0_building")]: n
            for n in scene.graph.nodes_geometry
            if n.endswith("_0_0_0_building")
        }
        if scene
        else {}
    )
    approaches = shapely.STRtree(
        [
            Point(xy)
            for f in scenery.features
            if f.kind in ("road", "steps", "bridge") and f.centerline is not None
            for xy in (f.centerline.coords[0], f.centerline.coords[-1])
        ]
        + [Point(d.origin) for group in scenery.entrances.values() for d in group]
    )
    metadata = {f["id"]: f for f in manifest["features"]}
    polys = [p for _, p, _ in features]
    tree = shapely.STRtree(polys)
    layer = trimesh.Scene()
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    records = []

    def add(name, meshes):
        batch = []
        faces = 0
        seq = 0
        for mesh in meshes:
            if len(mesh.faces) > 20000:
                raise ValueError("Oversize detail run")
            if faces + len(mesh.faces) > 20000:
                add_local(
                    trimesh.Scene(),
                    layer,
                    trimesh.util.concatenate(batch),
                    f"{name}_{seq}",
                    origin,
                    origin,
                )
                batch = []
                faces = 0
                seq += 1
            batch.append(mesh)
            faces += len(mesh.faces)
        if batch:
            add_local(
                trimesh.Scene(),
                layer,
                trimesh.util.concatenate(batch),
                f"{name}_{seq}",
                origin,
                origin,
            )

    for i, (fid, p, tags) in enumerate(features):
        row = metadata.get(fid)
        levels = tags.get("building:levels", "")
        ordinary = tags.get("building") in (
            "university",
            "college",
            "library",
            "apartments",
            "residential",
            "dormitory",
            "commercial",
            "office",
            "hotel",
            "mixed_use",
            "house",
            "retail",
            "detached",
        )
        infer_levels = local_eaves and not levels and ordinary
        if not (
            row
            and (infer_levels or (levels.isdigit() and 2 <= int(levels) <= 30))
            and not row["clipped_at_selection"]
            and len(row["pieces"]) == 1
        ):
            continue
        if (
            tags.get("building")
            in (
                "church",
                "cathedral",
                "parking",
                "garage",
                "stadium",
                "industrial",
                "warehouse",
            )
            or "building:part" in tags
            or "min_height" in tags
        ):
            continue
        piece = row["pieces"][0]
        if not piece["facade"].startswith("exterior shell"):
            continue
        neighbors = shapely.union_all(
            [polys[j] for j in tree.query(p.buffer(0.25)) if j != i]
        )
        shell = None
        if local_eaves:
            if fid not in shell_nodes:
                continue
            mat, key = scene.graph[shell_nodes[fid]]
            mat = mat.copy()
            mat[:3, 3] += origin
            shell = scene.geometry[key].copy()
            shell.apply_transform(mat)
        runs, n = facade(
            p,
            int(levels or 0),
            neighbors,
            survey,
            piece["min_roof_elevation_m"],
            shell,
            approaches if local_eaves else None,
        )
        if n:
            add("bays_" + fid, runs)
            records.append(
                {
                    "id": fid,
                    "name": row["name"],
                    "bays": n,
                    "mapped_levels": int(levels) if levels else None,
                }
            )
    for f in scenery.features:
        if f.kind != "steps" or not grid.polygon.covers(f.geometry.buffer(0.05)):
            continue
        parts = rails(f, survey)
        if parts:
            add("rail_" + f.id, parts)
            records.append({"id": f.id, "rail_segments_and_posts": len(parts)})
    output.mkdir(parents=True)
    extra = output / "details.glb"
    store_glb(layer, extra)
    # Append streams without decoding the source campus's materials or geometry.
    header, binary = original
    before = scene_signatures(original)
    blob = bytearray(binary)
    copy_scene(read_glb(extra), header, blob, lambda n: True, None)
    header["scenes"][0]["nodes"] = list(range(len(header["nodes"])))
    header["buffers"][0]["byteLength"] = len(blob)
    result = output / "campus.glb"
    result.write_bytes(wire_glb(header, blob))
    after = scene_signatures(read_glb(result))
    for name, (geometry, matrix) in before.items():
        assert after[name][0] == geometry
        np.testing.assert_array_equal(after[name][1], matrix)
    write_json(
        output / "detail.json",
        {
            "source": manifest["assembly_sha256"],
            "output": sha(result.read_bytes()),
            "original_meshes": len(before),
            "added_meshes": len(after) - len(before),
            "features": records,
            "uncertainty": "All window positions and materials inferred. Rail presence mapped; unspecified side, dimensions and finish inferred.",
        },
    )
    print(len(records), "features", len(after) - len(before), "new meshes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--local-eaves", action="store_true")
    args = parser.parse_args()
    main(args.source, args.output, args.local_eaves)
