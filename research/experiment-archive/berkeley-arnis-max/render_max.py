"""Render the pinned Arnis export in Worldblox's camera frame without opening Studio."""
import base64
from collections import Counter
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

manifest, world, out, helpers = map(Path, sys.argv[sys.argv.index("--") + 1:])
sys.path.insert(0, str(helpers))
import ijson

meta = json.loads((world / "manifest.json").read_text())
width, depth = meta["width_m"], meta["height_m"]
west, south, east, north = meta["bounds_wsen"]
center_mercator = np.arcsinh(np.tan(np.deg2rad((north + south) / 2)))
meters_per_stud = meta["meters_per_stud"]
ground_offset = 94 - meta["assembled_origin_east_up_south_m"][1]
radius = 6378137
palette = {
    "Grass": (91, 125, 65), "LeafyGrass": (55, 105, 58),
    "Asphalt": (66, 64, 62), "Concrete": (159, 154, 139),
    "Limestone": (186, 177, 142), "Brick": (132, 85, 65),
    "Sandstone": (173, 147, 109), "Water": (64, 110, 145),
    "Rock": (100, 97, 92), "Mud": (110, 87, 65), "Ground": (118, 104, 79), "Pavement": (135, 136, 133),
}
materials = {}

def material(color):
    if isinstance(color, str):
        color = palette.get(color, (143, 137, 125))
    elif isinstance(color, dict):
        color = tuple(color[k] for k in "rgb")
    if color not in materials:
        m = bpy.data.materials.new(str(color))
        channels = tuple(((v / 255 + 0.055) / 1.055) ** 2.4 if v > 10 else v / 3294.6 for v in color)
        m.diffuse_color = (*channels, 1)
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*channels, 1)
        m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
        materials[color] = m
    return materials[color]

def register(vertices):
    x, y, z = (vertices.astype(np.float64) * meters_per_stud).T
    lat = np.rad2deg(np.arctan(np.sinh(center_mercator - z / radius)))
    return np.column_stack((
        np.rad2deg(x / radius) * width / (east - west),
        (lat - (south + north) / 2) * depth / (north - south),
        y + ground_offset,
    )).astype(np.float32)

def arrays(data):
    def read(field, dtype):
        return (np.frombuffer(base64.b64decode(data[field + "B64"]), dtype)
                if field + "B64" in data else np.asarray(data[field], dtype=dtype))
    return read("vertices", "<f4").reshape(-1, 3), read("triangles", "<u4").reshape(-1, 3)

def mesh(name, data, origin, color, *, terrain=False):
    vertices, faces = arrays(data)
    if not len(faces):
        return
    assert faces.max() < len(vertices), name
    vertices = register(vertices + origin)
    mesh_data = bpy.data.meshes.new(name)
    mesh_data.vertices.add(len(vertices))
    mesh_data.vertices.foreach_set("co", vertices.ravel())
    mesh_data.loops.add(faces.size)
    mesh_data.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh_data.polygons.add(len(faces))
    mesh_data.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    if terrain and data.get("materialIndicesB64"):
        indices = np.frombuffer(base64.b64decode(data["materialIndicesB64"]), "<u4")
        for entry in data["materialPalette"]:
            mesh_data.materials.append(material(entry))
        if len(indices) == len(vertices):
            indices = indices[faces[:, 0]]
        assert len(indices) == len(faces), name
        mesh_data.polygons.foreach_set("material_index", indices.astype(np.int32))
    else:
        mesh_data.materials.append(material(color))
    mesh_data.update(calc_edges=False)
    bpy.context.collection.objects.link(bpy.data.objects.new(name, mesh_data))

def xyz(point):
    return np.array([point[k] for k in "xyz"], dtype=np.float32)

def barrier(data, origin):
    points = [xyz(p) for p in data["points"]]
    verts, faces = [], []
    for left, right in zip(points, points[1:]):
        start = len(verts)
        height = 3.0 if data["kind"] not in ("kerb", "chain") else 0.5
        up = np.array([0, height, 0])
        verts.extend((left, right, right + up, left + up))
        faces.extend(((start, start+1, start+2), (start, start+2, start+3)))
    mesh(data["id"], {"vertices": verts, "triangles": faces}, origin, "Concrete")

def landmark_targets():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(world / meta["assembly"]))
    targets = {}
    for name, label in (("South Hall", "south-hall"), ("Sather Tower", "campanile")):
        ids = [row["id"].replace(":", "_") for row in meta["features"] if name in (row.get("name") or "")]
        points = [obj.matrix_world @ Vector(v) for obj in bpy.context.scene.objects
                  if obj.type == "MESH" and any(f"_{fid}_" in obj.name for fid in ids)
                  for v in obj.bound_box]
        assert points, name
        targets[label] = [(min(p[d] for p in points) + max(p[d] for p in points)) / 2 for d in range(3)]
    return targets


def preview_terrain(cid, land, origin):
    # Keep the full class map and step the display mesh by four native posts.
    size = land["width"]
    assert size == land["depth"] == 256 and land["cellSizeStuds"] == 1
    y = np.array(land["heights"], dtype=np.float32).reshape(size, size)
    posts = np.arange(0, size+1, 4)
    xx, zz = np.meshgrid(posts, posts)
    sampled = np.minimum(posts, size-1)
    vertices = np.dstack((xx, y[np.ix_(sampled, sampled)], zz)).reshape(-1, 3)
    indexing = np.arange(xx.size).reshape(xx.shape)
    a, b, c, d = indexing[:-1,:-1], indexing[:-1,1:], indexing[1:,1:], indexing[1:,:-1]
    faces = np.stack((a,b,c,a,c,d),axis=-1).reshape(-1,3)
    name = "terrain_" + cid
    mesh(name, {"vertices": vertices, "triangles": faces}, origin, land["material"])
    surface = bpy.data.meshes[name]
    uv = (vertices[faces.ravel()][:,(0,2)] / size).astype(np.float32)
    surface.uv_layers.new().uv.foreach_set("vector", uv.ravel())
    labels = np.asarray(land.get("materials", [land["material"]] * (size*size)))
    colors = np.empty((size*size, 4), dtype=np.float32)
    for label in np.unique(labels):
        colors[labels == label] = material(str(label)).diffuse_color
    image = bpy.data.images.new(name, width=size, height=size, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(colors.ravel())
    image.pack()
    m = material(land["material"]).copy()
    texture = m.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    texture.interpolation = "Closest"
    m.node_tree.links.new(texture.outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    surface.materials[0] = m

def preview_building(item, origin):
    data = item["shellMesh"]
    mesh(item["id"], data, origin, item["wallColor"])
    if not item.get("roofColor"):
        return
    vertices, faces = arrays(data)
    p, q, r = vertices[faces].transpose(1,0,2)
    normals = np.cross(q-p, r-p)
    relative_height = vertices[faces,1].mean(axis=1) - vertices[:,1].min()
    roof = (normals[:,1] > 0.2*np.linalg.norm(normals,axis=1)) & (relative_height > 0.55*item["height"])
    surface = bpy.data.meshes[item["id"]]
    surface.materials.append(material(item["roofColor"]))
    surface.polygons.foreach_set("material_index", roof.astype(np.int32))

targets = landmark_targets()
bpy.ops.wm.read_factory_settings(use_empty=True)
counts = Counter()
with manifest.open("rb") as stream:
    for chunk in ijson.items(stream, "chunks.item", use_float=True):
        cid, origin = chunk["id"], xyz(chunk["originStuds"])
        land = chunk["terrain"]
        preview_terrain(cid, land, origin)
        counts["terrain"] += 1
        for item in chunk.get("buildings", []):
            preview_building(item, origin)
            counts["buildings"] += 1
        for item in chunk.get("roads", []):
            if not item.get("tunnel"):
                for layer, data in item["roadMesh"].items():
                    if isinstance(data, dict) and "vertices" in data and "triangles" in data:
                        mesh(item["id"] + "_" + layer, data, origin, item["color"])
                counts["visible_road_records"] += 1
        for item in chunk.get("water", []):
            mesh(item["id"], item["waterMesh"], origin, item["color"])
            counts["water"] += 1
        for item in chunk.get("props", []):
            if data := item.get("propMesh"):
                yaw = math.radians(item["yawDegrees"])
                c, s = math.cos(yaw), math.sin(yaw)
                vertices, faces = arrays(data)
                rotated = vertices @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)
                mesh(item["id"], {"vertices": rotated, "triangles": faces},
                     origin + xyz(item["position"]), "LeafyGrass" if item["kind"] == "tree" else "Concrete")
                counts["prop_meshes"] += 1
                counts["tree_meshes"] += item["kind"] == "tree"
        for item in chunk.get("barriers", []):
            barrier(item, origin)
            counts["barriers"] += 1
assert counts["terrain"] == 437 and counts["buildings"] == 384 and counts["tree_meshes"] > 0
print("RENDER_COUNTS", dict(counts), flush=True)

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 5
scene.cycles.use_denoising = True
scene.render.threads_mode = "FIXED"
scene.render.threads = 6
scene.world = bpy.data.worlds.new("Daylight")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.7, 0.8, 0.95, 1)
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.65
bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.rotation_euler = (math.radians(30), math.radians(-42), math.radians(-25))
sun.data.energy = 2.4
sun.data.angle = math.radians(8)
bpy.ops.object.camera_add()
camera = bpy.context.object
scene.camera = camera
camera.data.type = "ORTHO"
camera.data.clip_end = 9000
scene.render.resolution_x = 1200
scene.render.resolution_y = 800
scene.render.resolution_percentage = 100

def picture(name, target, offset, scale):
    camera.location = Vector(target) + Vector(offset)
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.ortho_scale = scale
    scene.render.filepath = str(out / ("arnis-" + name + ".png"))
    bpy.ops.render.render(write_still=True)


target = Vector((0,0,50))
camera.location = target + Vector((-180,-1120,1000))
camera.rotation_euler = (target-camera.location).to_track_quat("-Z","Y").to_euler()
camera.data.ortho_scale = 1800
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.clip_end = 9000
            space.shading.color_type = "TEXTURE"
            space.overlay.show_overlays = False
            space.region_3d.view_rotation = camera.rotation_euler.to_quaternion()
            space.region_3d.view_location = target
            space.region_3d.view_distance = 1750
            space.region_3d.view_perspective = "ORTHO"
bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve() / "Arnis-Berkeley-Max-Preview.blend"), compress=True)
picture("overview", target, (-180,-1120,1000), 1800)
picture("overhead", (0, 0, 30), (0, -0.01, 1500), 1600)
for label, center in targets.items():
    picture(label, center, (90, -65, 60), 160)
(out / "render-coverage.json").write_text(json.dumps({"geometry": counts, "landmark_camera_targets": targets}, indent=2) + "\n")
