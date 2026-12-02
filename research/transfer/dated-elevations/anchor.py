"""Register a dimensioned plan and elevations to a later building's mapped corners."""

from pathlib import Path
import hashlib, json, sys, shutil, tempfile
import numpy as np
import trimesh
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights
from worldblox.campus_building_grade import _world_mesh
from worldblox.export import write_json
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[1] / "world-feature-inventory"))
from package_hedges import RoofAssembly, append_mesh, set_mesh, digest


def solid(shape, z0, z1):
    mesh = trimesh.creation.extrude_polygon(shape, z1 - z0, engine="earcut")
    mesh.apply_transform([[1, 0, 0, 0], [0, 0, 1, z0], [0, 1, 0, 0], [0, 0, 0, 1]])
    return mesh


def project_plan(source, destination, xy):
    a = []
    b = []
    for (x, y), (u, v) in zip(source, destination):
        a.extend(
            [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        )
        b.extend([u, v])
    h = np.r_[np.linalg.solve(a, b), 1].reshape(3, 3)
    out = np.c_[xy, np.ones(len(xy))] @ h.T
    return out[:, :2] / out[:, 2, None]


def color(mesh, rgb):
    mesh.visual.vertex_colors = [*rgb, 255]
    return mesh


def construct(poly, corners, record, grade, foundation, detail, deep):
    roof = grade + record["roof_above_east_midpoint_m"]
    plan = record["plan"]
    court = Polygon(
        project_plan(
            plan["outer_nw_ne_se_sw"],
            [corners[k] for k in ("nw", "ne", "se", "sw")],
            np.array(plan["courtyard"]),
        )
    )
    assert poly.contains(court)
    inner_floor = grade + record["courtyard_floor_above_east_midpoint_m_estimated"]
    parts = {
        "podium": color(solid(poly, foundation, inner_floor), (159, 152, 142)),
        "upper": color(
            solid(poly.difference(court), inner_floor, roof), (169, 165, 155)
        ),
    }
    report = {}
    cutters = []
    for e in record["elevations"]:
        left, right = [corners[e[k]] for k in ("left_corner", "right_corner")]
        direction = right - left
        length = np.linalg.norm(direction)
        direction /= length
        outward = (left + right) / 2 - np.array(poly.centroid.coords[0])
        outward -= direction * (outward @ direction)
        outward /= np.linalg.norm(outward)
        openings = []
        styles = []
        divider_positions = []
        crossbar_positions = []
        groups = list(e["groups"])
        if deep:
            groups.extend(dict(g, style="loggia") for g in e["loggias"])
        for group in groups:
            count = group.get("subdivide", 1)
            for x0, x1 in group["bays"]:
                for index in range(count):
                    for y0, y1 in group["rows"]:
                        u0 = x0 + index * (x1 - x0) / count + (1.4 if index else 0)
                        u1 = (
                            x0
                            + (index + 1) * (x1 - x0) / count
                            - (1.4 if index + 1 < count else 0)
                        )
                        u0, u1 = (
                            (np.array([u0, u1]) - e["left"])
                            * length
                            / (e["right"] - e["left"])
                        )
                        h0, h1 = roof - (np.array([y1, y0]) - e["roof_y"]) * record[
                            "roof_above_east_midpoint_m"
                        ] / (e["grade_mid_y"] - e["roof_y"])
                        openings.append(box(u0, h0, u1, h1))
                        styles.append(group["style"])
                        positions = group.get("divider_fractions")
                        bars = group.get("crossbar_fractions")
                        crossbar_positions.append(bars[index] if bars else 0.57)
                        divider_positions.append(positions[index] if positions else 0.5)
        # Model a masonry layer and reveal behind its front face. Plain backing stays at the map outline.
        transform = np.array(
            [
                [direction[0], 0, outward[0], left[0]],
                [0, 1, 0, 0],
                [direction[1], 0, outward[1], left[1]],
                [0, 0, 0, 1],
            ]
        )

        def layer(shape, near, far):
            mesh = trimesh.creation.extrude_polygon(shape, far - near, engine="earcut")
            mesh.apply_translation([0, 0, near])
            mesh.apply_transform(transform)
            return mesh

        wall = box(0, foundation, length, roof).difference(unary_union(openings))
        parts[e["side"] + "_masonry"] = color(
            layer(wall, 0.008, 0.215), (148, 144, 135)
        )
        depths = [
            -0.94 if deep and style in ("loggia", "entrance") else 0.032
            for style in styles
        ]
        panes = [layer(o, depth - 0.03, depth) for o, depth in zip(openings, depths)]
        if deep:
            cutters.extend(
                layer(o, -1.02, 0.04)
                for o, style in zip(openings, styles)
                if style in ("loggia", "entrance")
            )
        parts[e["side"] + "_glazing"] = color(
            trimesh.util.concatenate(panes), (82, 105, 116)
        )
        if detail:
            # Profile sizes are inferred. Bay layout and band elevations come from the two sheets.
            faces = []
            frames = []
            piers = []
            podium = roof - (e["podium_top_y"] - e["roof_y"]) * record[
                "roof_above_east_midpoint_m"
            ] / (e["grade_mid_y"] - e["roof_y"])
            bottom_wall = wall.intersection(box(-1, foundation - 1, length + 1, podium))
            faces.append(layer(bottom_wall, 0.215, 0.228))
            for yp in e["belt_pixels"]:
                z = roof - (yp - e["roof_y"]) * record["roof_above_east_midpoint_m"] / (
                    e["grade_mid_y"] - e["roof_y"]
                )
                frames.append(layer(box(0, z - 0.065, length, z + 0.065), 0.215, 0.36))
            for aperture, style, divider_position, crossbar_position in zip(
                openings, styles, divider_positions, crossbar_positions
            ):
                x0, y0, x1, y1 = aperture.bounds
                w, h = x1 - x0, y1 - y0
                inset = 0.055
                rim = aperture.difference(
                    box(x0 + inset, y0 + inset, x1 - inset, y1 - inset)
                )
                frames.append(layer(rim, 0.032, 0.155))
                if style == "loggia":
                    # A low front guard and recessed inner surface are visible in the orthographic drawings.
                    frames.append(
                        layer(box(x0, y0 + 0.96, x1, y0 + 1.02), 0.052, 0.112)
                    )
                    for u in (0.25, 0.5, 0.75):
                        xc = x0 + u * w
                        frames.append(
                            layer(
                                box(xc - 0.028, y0, xc + 0.028, y0 + 0.98), 0.06, 0.11
                            )
                        )
                elif style == "entrance" and deep:
                    for u in (0.25, 0.5, 0.75):
                        xc = x0 + u * w
                        frames.append(
                            layer(box(xc - 0.06, y0, xc + 0.06, y1), -0.936, -0.78)
                        )
                    for z in (y0 + 2.4, y0 + 0.56 * h):
                        frames.append(
                            layer(box(x0, z - 0.07, x1, z + 0.07), -0.936, -0.77)
                        )
                    frames.append(
                        layer(
                            box(x0, y0 + 0.53 * h, x1, y0 + 0.53 * h + 0.22),
                            -0.84,
                            0.52,
                        )
                    )
                elif style == "three_recessed_bays":
                    for u in (0.25, 0.5, 0.75):
                        xc = x0 + u * w
                        piers.append(
                            layer(box(xc - 0.16, y0, xc + 0.16, y1), 0.035, 0.40)
                        )
                    for z in (y0 + 0.16 * h, y1 - 0.16 * h):
                        frames.append(
                            layer(box(x0, z - 0.045, x1, z + 0.045), 0.035, 0.115)
                        )
                else:
                    divisions = {"sash": 2, "storefront": 4, "entrance": 6}[style]
                    for u in range(1, divisions):
                        xc = x0 + w * (divider_position if style == "sash" else u / divisions)
                        frames.append(
                            layer(
                                box(xc - 0.027, y0 + inset, xc + 0.027, y1 - inset),
                                0.032,
                                0.10,
                            )
                        )
                    z = y0 + h * (crossbar_position if style == "sash" else 0.62)
                    frames.append(
                        layer(
                            box(x0 + inset, z - 0.036, x1 - inset, z + 0.036),
                            0.032,
                            0.125,
                        )
                    )
            parts[e["side"] + "_base_finish"] = color(
                trimesh.util.concatenate(faces), (100, 96, 91)
            )
            parts[e["side"] + "_bands_and_frames"] = color(
                trimesh.util.concatenate(frames), (70, 73, 73)
            )
            if piers:
                parts[e["side"] + "_piers"] = color(
                    trimesh.util.concatenate(piers), (145, 141, 132)
                )
        report[e["side"]] = dict(
            openings=len(openings),
            length_m=length,
            first_center_local=list(openings[0].centroid.coords[0]),
            left=left.tolist(),
            axis=direction.tolist(),
            normal=outward.tolist(),
        )
    if cutters:
        for key in ("podium", "upper"):
            body = parts[key]
            rgb = body.visual.vertex_colors[0, :3]
            result = trimesh.boolean.difference([body, *cutters], engine="manifold")
            if not result.is_volume:
                raise ValueError("Recesses broke the shell")
            parts[key] = color(result, rgb)
    return parts, dict(
        roof_elevation_m=roof,
        east_sidewalk_m=grade,
        courtyard_floor_m=inner_floor,
        courtyard_area_m2=court.area,
        courtyard_center=list(court.representative_point().coords[0]),
        facades=report,
    )


def package(base, record, out, detail, deep):
    m = json.loads((base / "manifest.json").read_bytes())
    sources = json.loads((base / "sources.json").read_bytes())
    q = json.loads((base / "quality.json").read_bytes())
    assert digest(base / "campus.glb") == m["assembly_sha256"]
    grid = Grid(m["bounds_wsen"])
    shapes, _, src = load_map(grid, Path(".cache/osm"))
    assert src["responses_sha256"] == sources["map"]["responses_sha256"]
    fid = record["feature"]
    poly = next(p for k, p, t in shapes if k == fid)
    pts = np.array(poly.exterior.coords[:-1])
    assert len(pts) == 4
    north, south = np.split(pts[np.argsort(pts[:, 1])], 2)
    nw, ne = north[np.argsort(north[:, 0])]
    sw, se = south[np.argsort(south[:, 0])]
    corners = dict(nw=nw, ne=ne, sw=sw, se=se)
    scene = trimesh.load_scene(base / "campus.glb", process=False)
    (node,) = [n for n in scene.graph.nodes_geometry if "_" + fid + "_" in n]
    origin = np.array(m["assembled_origin_east_up_south_m"])
    (row,) = [r for r in m["tiles"] if node.startswith(r["id"] + "_")]
    translation = scene.graph[node][0][:3, 3] + origin
    shell = _world_mesh(scene, [node], origin)
    tiles = {t.key for t in grid.tiles() if t.polygon.intersects(poly.buffer(35))}
    terrain = _world_mesh(
        scene,
        [
            n
            for n in scene.graph.nodes_geometry
            if n[:7] in tiles and n.endswith("_ground")
        ],
        origin,
    )
    oxford = (ne + se) / 2
    grade = mesh_heights(terrain, np.array([oxford + [2, 0]]))[0]
    parts, report = construct(
        poly, corners, record, grade, shell.bounds[0, 1], detail, deep
    )
    report["previous_highest_roof_m"] = float(shell.bounds[1, 1])
    report["design_record"] = record
    # Split connected components into Studio-sized batches, preserving every closed solid.
    from worldblox.export import scenery_groups

    parts = {
        f"{name}_{index}": v
        for name, parts_mesh in parts.items()
        for index, (_, v) in enumerate(scenery_groups([(name, parts_mesh)]))
    }
    old_n = len(shell.faces)
    new_n = sum(len(v.faces) for v in parts.values())
    num = len(parts) - 1
    shutil.copytree(base, out, ignore=shutil.ignore_patterns("*.png", "*.jpg"))
    for mesh in parts.values():
        assert len(mesh.faces) <= 20000 and mesh.is_volume
        mesh.apply_translation(-translation)
    for path in (row["glb"], "campus.glb"):
        assembly = RoofAssembly((base / path).read_bytes())
        (prim,) = assembly.tree["meshes"][assembly.nodes[node]["mesh"]]["primitives"]
        prim.pop("material", None)
        prim["attributes"] = {"POSITION": 0, "COLOR_0": 0}
        for name, mesh in parts.items():
            if name == "podium_0":
                set_mesh(assembly, node, mesh)
            else:
                append_mesh(
                    assembly,
                    node.removesuffix("_building") + "_dated_" + name,
                    mesh,
                    row["id"] + "_ground",
                )
        assembly.write(out / path)
    row.update(
        sha256=digest(out / row["glb"]),
        triangles=row["triangles"] + new_n - old_n,
        meshes=row["meshes"] + num,
    )
    m.update(
        assembly_sha256=digest(out / "campus.glb"),
        assembly_bytes=(out / "campus.glb").stat().st_size,
    )
    feature = next(f for f in m["features"] if f["id"] == fid)
    (piece,) = feature["pieces"]
    old = piece["roof_method"]
    for prop in ("roof_fit", "planar_shell_selection", "roof_samples"):
        piece.pop(prop, None)
    piece.update(
        roof_method="dated plan and elevation",
        roof_color="neutral estimated finish",
        wall_color="estimated masonry and glass palette",
        facade="two registered design elevations",
        min_roof_elevation_m=report["courtyard_floor_m"],
        max_roof_elevation_m=report["roof_elevation_m"],
    )
    q["roof_methods"][old] -= 1
    q["roof_methods"][piece["roof_method"]] = 1
    q["triangles"] += new_n - old_n
    q["mesh_count"] += num
    q["largest_mesh_triangles"] = max(
        q["largest_mesh_triangles"], max(len(v.faces) for v in parts.values())
    )
    sources["dated_elevation_trial"] = report
    cams = []
    for side in ("east", "south"):
        r = report["facades"][side]
        mid = np.array(r["left"]) + 0.53 * r["length_m"] * np.array(r["axis"])
        eye = mid + 20 * np.array(r["normal"]) - 10 * np.array(r["axis"])
        eyeh = mesh_heights(terrain, eye[None, :])[0]
        cams.append(
            dict(
                eye=([eye[0], eyeh + 1.65, eye[1]] - origin).tolist(),
                target=([mid[0], grade + 11, mid[1]] - origin).tolist(),
            )
        )
    for name, data in [
        ("manifest", m),
        ("quality", q),
        ("sources", sources),
        ("cameras", cams),
    ]:
        write_json(out / (name + ".json"), data)
    verify(out)


if __name__ == "__main__":
    base, record, out = map(Path, sys.argv[1:4])
    assert not out.exists()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "region"
        package(
            base,
            json.loads(record.read_bytes()),
            stage,
            "--details" in sys.argv[4:],
            "--deep" in sys.argv[4:],
        )
        stage.rename(out)
