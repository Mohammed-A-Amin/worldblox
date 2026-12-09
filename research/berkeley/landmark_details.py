"""Build sourced exterior landmark details on the pinned Berkeley campus frame."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import Polygon, box
import trimesh

from worldblox import mapdata
from worldblox.export import linear_colors, write_json
from worldblox.grid import Grid
from worldblox.verify import verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STONE = (196, 188, 173)
TRIM = (220, 211, 193)
SHADE = (171, 161, 147)
DARK = (53, 62, 63)
GLASS = (76, 102, 116)
BRONZE = (54, 48, 31)


def arch(center, floor, width, height):
    radius = width / 2
    spring = floor + height - radius
    curved = [(center + radius * np.cos(t), spring + radius * np.sin(t))
              for t in np.linspace(0, np.pi, 15)]
    return Polygon([(center - radius, floor), (center + radius, floor), *curved])


class Relief:
    """Exterior solids in a measured wall frame. Horizontal z points out of the wall."""

    def __init__(self, origin, tangent, normal, groups):
        self.origin = np.asarray(origin)
        self.basis = np.array([[tangent[0], 0, tangent[1]], [0, 1, 0], [normal[0], 0, normal[1]]])
        self.groups = groups

    def add(self, name, mesh, color):
        mesh.vertices = mesh.vertices @ self.basis + self.origin
        if np.linalg.det(self.basis) < 0:
            mesh.invert()
        mesh.visual.vertex_colors = [*color, 255]
        self.groups[name].append(mesh)

    def solid(self, name, polygon, start, depth, color):
        if polygon.is_empty:
            return
        for piece in shapely.get_parts(polygon):
            mesh = trimesh.creation.extrude_polygon(piece, depth, engine="manifold")
            mesh.vertices[:, 2] += start
            self.add(name, mesh, color)

    def rectangle(self, name, bounds, start, depth, color):
        self.solid(name, box(*bounds), start, depth, color)


def frustum(center, tangent, normal, lower_width, upper_width, bottom, top):
    square = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    vertices = []
    for width, y in ((lower_width, bottom), (upper_width, top)):
        plan = square * width @ np.array([tangent, normal]) + center
        vertices.extend((x, y, z) for x, z in plan)
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(((i, i + 4, j), (j, i + 4, j + 4)))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.fix_normals()
    return mesh


def campanile(footprint):
    groups = defaultdict(list)
    center = np.array(footprint.centroid.coords[0])
    ring = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)
    edges = np.diff(ring, axis=0)
    tangent = max(edges, key=lambda v: abs(v[0]))
    tangent = tangent / np.linalg.norm(tangent)
    if tangent[0] < 0:
        tangent *= -1
    normal = np.array([-tangent[1], tangent[0]])
    observations = json.loads((HERE / "campanile-views/fit.json").read_text())["tower"]
    cap = observations["roof_white_to_green_cap"]["world_east_north_navd88_m"][2]
    tip = observations["finial_tip"]["world_east_north_navd88_m"][2]
    # Aperture positions and bands are scaled observations from the exterior photograph.
    # The two narrow roof targets above use independent metric registration.
    def block(name, lower, upper, y0, y1, color):
        mesh = frustum(center, tangent, normal, lower, upper, y0, y1)
        mesh.visual.vertex_colors = [*color, 255]
        groups[name].append(mesh)

    block("granite", 10.35, 10.35, 98.35, 100.3, STONE)
    block("trim", 10.55, 9.5, 100.3, 101.1, TRIM)
    block("granite", 9.2, 9.2, 101.1, 104.2, STONE)
    block("trim", 9.45, 7.6, 104.2, 105.1, TRIM)
    block("granite", 7.55, 7.22, 105.1, 161.45, STONE)
    block("trim", 7.66, 7.86, 161.45, 162.25, TRIM)
    block("trim", 7.94, 8.12, 171.15, 172.25, TRIM)
    block("marble_spire", 6.9, .62, 172.25, cap, (209, 211, 203))
    block("finial", .74, .09, cap, tip, (97, 129, 120))

    for axis, outward in ((tangent, normal), (-tangent, -normal), (normal, -tangent), (-normal, tangent)):
        surface = Relief([*center[:1], 0, center[1]], axis, outward, groups)
        holes = [arch(x, 163.15, 1.65, 6.1) for x in (-2.15, 0, 2.15)]
        surface.solid("belfry", box(-3.82, 162.25, 3.82, 171.15).difference(shapely.union_all(holes)),
                      3.44, .38, STONE)
        for window in holes:
            surface.solid("trim", window.buffer(.15).difference(window), 3.82, .15, TRIM)
        for x in (-3.45, 3.45):
            surface.rectangle("trim", (x - .32, 172.25, x + .32, 173.6), 3.18, .64, TRIM)
            surface.solid("trim", Polygon([(x-.31, 173.6), (x+.31, 173.6), (x, 175.55)]), 3.26, .48, TRIM)
        for y in (111.8, 119.8, 127.8, 135.8, 143.8, 151.4):
            radius = (7.55 + (7.22 - 7.55) * (y - 105.1) / (161.45 - 105.1)) / 2
            surface.solid("shaft_openings", arch(0, y, .30, 1.70), radius + .015, .018, DARK)
        for k in range(12):
            t = k * np.pi / 6
            x, y = 2.00 * np.sin(t), 157.9 + 2.00 * np.cos(t)
            surface.rectangle("clock", (x-.085, y-.14, x+.085, y+.14), 3.64, .05, BRONZE)
        for x, y, w in ((-.98, 158.50, .16), (1.61, 158.28, .12)):
            tail = np.array([0, 157.9])
            point = np.array([x, y])
            vec = point - tail
            cross = np.array([-vec[1], vec[0]]) * w / np.linalg.norm(vec)
            surface.solid("clock", Polygon([tail-cross, point, tail+cross]), 3.67, .06, BRONZE)
    return groups


def wheeler_wall_frame(footprint, south_door):
    # Select the principal south wall through the mapped doorway and its collinear segments.
    ring = np.asarray(footprint.exterior.coords)
    door = np.asarray(south_door["east_south_m"])
    segment = np.argmin(np.linalg.norm(ring[:-1] - door, axis=1))
    assert np.linalg.norm(ring[segment] - door) < .03
    a, b = ring[segment - 1], ring[segment + 1]
    tangent = (b - a) / np.linalg.norm(b - a)
    if tangent[0] < 0:
        tangent *= -1
    on_line = ring[np.abs((ring - door) @ np.array([-tangent[1], tangent[0]])) < .08]
    limits = (on_line - door) @ tangent
    west, east = limits.min(), limits.max()
    normal = np.array([-tangent[1], tangent[0]])
    if footprint.covers(shapely.Point(door + normal * .7)):
        normal *= -1
    width = east - west
    assert 55 < width < 70 and abs(limits.min()) > 5
    return door, tangent, normal, west, east


def wheeler(footprint, south_door):
    door, tangent, normal, west, east = wheeler_wall_frame(footprint, south_door)
    width = east - west
    floor = south_door["threshold_elevation_m"]
    groups = defaultdict(list)
    wall = Relief([door[0], floor, door[1]], tangent, normal, groups)
    station = lambda fraction: west + width * fraction
    left, right = station(.055), station(.945)
    for y, thickness, depth in ((4.8,.48,.38),(5.43,.20,.22),(15.5,.40,.48),(16.15,.33,.65)):
        wall.rectangle("horizontal_stonework", (left, y, right, y+thickness), .035, depth, TRIM)
    center = np.linspace(.257, .748, 7)
    positions = np.asarray(list(map(station, [.115, *center, .885])))
    nearest = np.argmin(abs(positions))
    # The mapped south approach terminates at one ground-floor bay.
    positions[nearest] = 0.0
    base_band = box(left, .20, right, .52)
    base_band = base_band.difference(shapely.union_all([box(x-1.46, 0, x+1.46, 1) for x in positions]))
    wall.solid("horizontal_stonework", base_band, .035, .28, TRIM)
    for x in positions:
        sill = 0.0 if x == 0 else .20
        doorway = arch(x, sill, 2.9, 4.35 - sill)
        wall.solid("arched_entrances", doorway, .042, .035, (94, 76, 56))
        wall.solid("carved_trim", doorway.buffer(.185).difference(doorway), .068, .20, TRIM)
        wall.rectangle("entrance_joinery", (x-.72,sill+.05,x+.72,2.5), .104, .06, (148,112,64))
        wall.rectangle("entrance_joinery", (x-.042,sill+.03,x+.042,2.55), .165, .035, SHADE)
        wall.rectangle("entrance_joinery", (x-.95,2.45,x+.95,2.55), .165, .035, TRIM)
    for level in (6.1, 10.42):
        for x in map(station, center):
            opening = box(x - 1.02, level, x + 1.02, level + 3.3)
            wall.solid("glazing", opening, .041, .035, GLASS)
            wall.solid("carved_trim", opening.buffer(.16, join_style="mitre").difference(opening), .075, .15, TRIM)
            for dx in (-.34,.34):
                wall.rectangle("mullions", (x+dx-.025,level,x+dx+.025,level+3.3), .08, .07, TRIM)
            for dy in (1.12,2.2):
                wall.rectangle("mullions", (x-1.02,level+dy-.033,x+1.02,level+dy+.033), .08, .07, TRIM)
    for x in map(station, (.115,.885)):
        window=arch(x,5.85,3.4,8.45)
        wall.solid("glazing",window,.041,.04,GLASS)
        wall.solid("carved_trim",window.buffer(.20).difference(window),.086,.22,TRIM)
        for dx in (-.55,.55):
            wall.rectangle("mullions",(x+dx-.044,5.9,x+dx+.044,13.45),.085,.10,TRIM)
        for y in (7.45,9.25,11.05,12.60):
            wall.rectangle("mullions",(x-1.60,y-.045,x+1.60,y+.045),.085,.10,TRIM)
    spacing = center[1]-center[0]
    columns = np.r_[center-spacing/2,center[-1]+spacing/2]
    rotation=trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0])
    for x in map(station, columns):
        column=trimesh.creation.cylinder(radius=.42,height=8.85,sections=18,transform=rotation)
        column.apply_translation([x,10.48,.46])
        wall.add("columns",column,STONE)
        for y,h,w in ((5.68,.35,1.05),(6.00,.25,.90),(15.00,.33,.98),(15.29,.32,1.12)):
            wall.rectangle("column_caps",(x-w/2,y,x+w/2,y+h),.024,w,TRIM)
    for x in map(station, (.058,.177,.822,.943)):
        wall.rectangle("wing_pilasters",(x-.40,5.72,x+.40,15.32),.030,.42,STONE)
    return groups


def insert_landmarks(base, composite, output, combined_output):
    m = json.loads((base / "manifest.json").read_text())
    grid = Grid(m["bounds_wsen"], m["tile_size_m"])
    with patch.object(mapdata, "urlopen", side_effect=RuntimeError("Missing frozen OSM")):
        buildings, _, source = mapdata.load_map(grid, ROOT / ".cache/osm")
    sources = (base / "sources.json").read_bytes()
    assert source["responses_sha256"] == json.loads(sources)["map"]["responses_sha256"]
    polygons = {key: polygon for key, polygon, _ in buildings}
    features = {entry["id"]: entry for entry in m["features"]}
    door = next(d for d in features["r7981332"]["pieces"][0]["mapped_doors"] if d["osm_node"] == 12632518271)
    items = [
        ("w1013163515", campanile(polygons["w1013163515"]), {"w1013163515", "w24024507.0"}),
        ("r7981332", wheeler(polygons["r7981332"], door), set()),
    ]
    helpers = runpy.run_path(str(ROOT / "research/transfer/path-junctions/close_paving_corner.py"))
    raw_type, append, digest = [helpers[k] for k in ("RoofAssembly", "append_mesh", "digest")]
    origin = np.asarray(m["assembled_origin_east_up_south_m"])
    assert digest(base / "campus.glb") == m["assembly_sha256"]
    assembly = raw_type((base / "campus.glb").read_bytes())
    detailed = raw_type(composite.read_bytes())
    output.mkdir()
    (output / "tiles").mkdir()
    (output / "terrain").symlink_to((base / "terrain").resolve(), target_is_directory=True)
    combined_output.parent.mkdir(exist_ok=True)
    for path in ("scale-28m.glb", "place_tiles.luau"):
        os.link(base / path, output / path)
    receipt = []
    for feature, groups, replace_ids in items:
        tile_id = features[feature]["owner"]
        tile = next(t for t in m["tiles"] if t["id"] == tile_id)
        assert digest(base / tile["glb"]) == tile["sha256"]
        raw = raw_type((base / tile["glb"]).read_bytes())
        remove = {name for name in raw.nodes if any(name.startswith(f"{tile_id}_{r}_") for r in replace_ids)}
        for scene in (raw, assembly, detailed):
            tree = scene.tree
            assert tree["scenes"][0]["nodes"] == list(range(len(tree["nodes"])))
            assert all("children" not in node for node in tree["nodes"])
            tree["nodes"] = [node for node in tree["nodes"] if node["name"] not in remove]
            tree["scenes"][0]["nodes"] = list(range(len(tree["nodes"])))
            for name in remove:
                del scene.nodes[name]
        names = []
        for section, components in sorted(groups.items()):
            mesh = trimesh.util.concatenate(components)
            assert mesh.is_volume and len(mesh.faces) < 20000, (section, mesh.is_watertight)
            mesh.visual.vertex_colors = linear_colors(mesh.visual.vertex_colors)
            mesh.apply_translation(-origin-np.asarray(tile["translation_in_assembled_m"]))
            name = f"{tile_id}_{feature}_landmark_{section}"
            for scene in (raw, assembly, detailed):
                append(scene, name, mesh, tile_id + "_ground")
            names.append(name)
        path = output / tile["glb"]
        raw.write(path)
        checked = trimesh.load_scene(path, process=False)
        tile.update(sha256=digest(path), meshes=len(checked.geometry),
                    triangles=sum(len(mesh.faces) for mesh in checked.geometry.values()))
        receipt.append({"feature":feature,"node_names":names,"replaced_shells":sorted(remove)})
    for tile in m["tiles"]:
        if not (output / tile["glb"]).exists():
            os.link(base / tile["glb"], output / tile["glb"])
    assembly.write(output / "campus.glb")
    detailed.write(combined_output)
    m.update(assembly_sha256=digest(output/"campus.glb"), assembly_bytes=(output/"campus.glb").stat().st_size)
    write_json(output/"manifest.json",m)
    (output/"sources.json").write_bytes(sources)
    verify(output)
    write_json(combined_output.with_suffix(".json"), {
        "base_composite_sha256":digest(composite), "output_sha256":digest(combined_output),
        "landmarks":receipt,
        "references":[
            "https://news.berkeley.edu/2015/01/21/towering-tribute-campus-to-celebrate-campaniles-100th/",
            "https://news.berkeley.edu/2017/08/23/modernized-wheeler-hall-reopens-at-age-100/",
            "research/berkeley/campanile-views/fit.json",
        ],
        "limitations":"Named exterior features and approximate proportions from photos. Measured roof targets where supplied, mapped base geometry, and Wheeler's south doorway position set the frame. Wheeler detail covers the principal south elevation.",
    })


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("composite",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("combined_output",type=Path)
    args=parser.parse_args()
    insert_landmarks(args.base,args.composite,args.output,args.combined_output)
