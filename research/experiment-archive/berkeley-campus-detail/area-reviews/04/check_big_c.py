"""Replay the area 04 Big C mesh and audit selected native geometry offline."""

import base64
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from shapely import constrained_delaunay_triangles
from shapely.geometry import LineString, Point, Polygon, box
import trimesh

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parents[1]
ROOT = OUT.parents[3]
NATIVE = ROOT / "build/berkeley-native-p516"
GEOMETRY = NATIVE / "Rebuilt/geometry"
STREETS = NATIVE / "Roblox Studio/Campus"
TILES = {"r00_c09", "r00_c10"}
TRACE = [
    (238, 267), (278, 235), (353, 196), (397, 183), (407, 187),
    (425, 209), (429, 238), (386, 268), (379, 260), (409, 234),
    (397, 215), (382, 199), (325, 226), (276, 250), (261, 266),
    (263, 276), (281, 295), (324, 284), (336, 289), (330, 298),
    (278, 308), (263, 301),
]
OFFSET_M = 0.035


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def selected_meshes(place, metadata, origin, meters_per_stud):
    """Stream XML and base64-decode only the selected tiles' non-ground batches."""
    pending = dict(metadata)
    stack = []
    with place.open("rb") as handle:
        for event, item in ET.iterparse(handle, events=("start", "end")):
            if event == "start":
                stack.append(item)
                continue
            if item.tag == "Item":
                name = item.findtext('Properties/string[@name="Name"]')
                if item.attrib.get("class") == "Folder" and name in pending:
                    chunks = [
                        child.findtext('Properties/string[@name="Value"]')
                        for child in item.findall("Item")
                    ]
                    record = pending.pop(name)
                    payload = base64.b64decode("".join(chunks))
                    counts = record["counts"]
                    positions = np.frombuffer(payload, "<f4", count=counts[0] * 3).reshape(-1, 3)
                    offset = sum(count * width for count, width in zip(counts, (12, 12, 8, 4)))
                    indices = np.frombuffer(payload, "<u2", offset=offset).reshape(-1, 3, len(counts))
                    positions = (positions.astype(float) + record["center"]) * meters_per_stud
                    yield record["node"], (positions + origin)[indices[:, :, 0]]
                    if not pending:
                        break
                if item.attrib.get("class") != "StringValue" or len(stack) < 2:
                    item.clear()
                    if len(stack) > 1:
                        stack[-2].remove(item)
            stack.pop()
    assert not pending, sorted(pending)


def triangles(tile, heights):
    west, north, east, south = tile
    rows, cols = heights.shape
    xx, zz = np.meshgrid(np.linspace(west, east, cols), np.linspace(north, south, rows))
    posts = np.stack((xx, heights, zz), axis=-1)
    for row in range(rows - 1):
        for col in range(cols - 1):
            a, b = posts[row, col:col + 2]
            c, d = posts[row + 1, col:col + 2]
            yield np.array((a, c, b))
            yield np.array((b, c, d))


def generate():
    manifest = read(GEOMETRY / "manifest.json")
    tiles = {t["id"]: t["bounds_east_south_m"] for t in manifest["tiles"] if t["id"] in TILES}
    tile = tiles["r00_c10"]
    origin = manifest["assembled_origin_east_up_south_m"]
    tile_origin = [tile[0], origin[1], tile[1]]
    domain = box(tiles["r00_c09"][0], 0, tile[2], tile[3])
    west, south, east, north = manifest["bounds_wsen"]
    width, height = manifest["width_m"], manifest["height_m"]

    def project(lon, lat):
        return (lon - west) * width / (east - west), (north - lat) * height / (north - south)

    aerial = read(OUT / "aerial-source.json")
    extent = aerial["extent"]
    polygon = Polygon([
        project(
            extent["xmin"] + (extent["xmax"] - extent["xmin"]) * x / aerial["width"],
            extent["ymax"] - (extent["ymax"] - extent["ymin"]) * y / aerial["height"],
        )
        for x, y in TRACE
    ])
    assert polygon.is_valid and box(*tile).contains(polygon)
    heights_path = GEOMETRY / "terrain/r00_c10.npy"
    faces = []
    planes = []
    for terrain_triangle in triangles(tile, np.load(heights_path)):
        xz = terrain_triangle[:, [0, 2]]
        triangle = Polygon(xz)
        patch = triangle.intersection(polygon)
        if patch.area <= 1e-10:
            continue
        plane = np.linalg.solve(np.column_stack((xz, np.ones(3))), terrain_triangle[:, 1])
        for piece in constrained_delaunay_triangles(patch).geoms:
            points = np.array(piece.exterior.coords[:3])
            if piece.exterior.is_ccw:
                points = points[::-1]
            ys = np.column_stack((points, np.ones(3))) @ plane + OFFSET_M
            faces.append(np.column_stack((points[:, 0], ys, points[:, 1])) - tile_origin)
            planes.append(plane)

    mesh = trimesh.Trimesh(
        vertices=np.concatenate(faces),
        faces=np.arange(len(faces) * 3).reshape(-1, 3),
        process=False,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name="Big C yellow painted concrete",
        baseColorFactor=[236, 189, 56, 255],
        roughnessFactor=0.88,
        metallicFactor=0.0,
    ))
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="n2582763312_big_c_painted_concrete")
    model = OUT / "n2582763312-big-c.glb"
    scene.export(model)
    reopened = trimesh.load_scene(model, process=False).to_geometry()
    assert len(reopened.faces) == len(faces) and np.all(reopened.face_normals[:, 1] > 0)
    world_faces = reopened.triangles + tile_origin
    coverage = sum(Polygon(face[:, [0, 2]]).area for face in world_faces)
    assert abs(coverage - polygon.area) < 0.001
    gaps = []
    for face, plane in zip(world_faces, planes, strict=True):
        ground = np.column_stack((face[:, [0, 2]], np.ones(3))) @ plane
        gaps.extend(face[:, 1] - ground)
    assert max(abs(np.array(gaps) - OFFSET_M)) < 0.0001

    terrain_pairs = {}
    for key in sorted(TILES):
        relative = Path("terrain") / f"{key}.npy"
        baseline = np.load(GEOMETRY / relative)
        integrated = np.load(DETAIL / "complete/Rebuilt/geometry" / relative)
        terrain_pairs[key] = {
            "posts": list(baseline.shape),
            "elevation_range_m": [float(baseline.min()), float(baseline.max())],
            "max_integrated_post_delta_m": float(np.max(np.abs(baseline - integrated))),
        }

    conversion = read(STREETS / "conversion.json")
    by_key = {
        m["key"]: m for m in conversion["meshes"]
        if m["node"].split("_", 2)[:2] in [["r00", "c09"], ["r00", "c10"]]
        and not m["node"].endswith("_ground")
        or m["node"].startswith("r00_c08_w319200451_")
    }
    overlap = {}
    grass_clearances = []
    boundary_building = {}
    mesh_patches = [Polygon(face[:, [0, 2]]) for face in world_faces]
    face_counts = {}
    for name, batch in selected_meshes(STREETS / conversion["place"], by_key, origin, conversion["metersPerStud"]):
        if name.startswith("r00_c08"):
            boundary_building[name] = {
                "triangles": len(batch),
                "vertices_east_of_area_boundary": int(np.count_nonzero(batch[:, :, 0] > domain.bounds[0])),
                "max_east_m": float(batch[:, :, 0].max()),
            }
            continue
        face_counts[name] = len(batch)
        if name.startswith("r00_c10"):
            hits = []
            for face in batch:
                projected = Polygon(face[:, [0, 2]])
                if projected.is_valid and projected.intersects(polygon):
                    area = projected.intersection(polygon).area
                    hits.append(area)
                    if "grass" in name and area > 1e-10:
                        target = np.column_stack((face[:, [0, 2]], np.ones(3)))
                        grass_plane = np.linalg.solve(target, face[:, 1])
                        for patch, terrain_plane in zip(mesh_patches, planes, strict=True):
                            crossing = patch.intersection(projected)
                            if crossing.area > 1e-10:
                                points = np.asarray(crossing.exterior.coords)
                                offsets = (
                                    np.column_stack((points, np.ones(len(points))))
                                    @ (terrain_plane - grass_plane) + OFFSET_M
                                )
                                grass_clearances.extend(offsets)
            overlap[name] = {"intersecting_faces": len(hits), "summed_projected_overlap_m2": sum(hits)}

    # Check equal-height posts on the common east-west tile boundary.
    seam = float(np.max(np.abs(
        np.load(GEOMETRY / "terrain/r00_c09.npy")[:, -1] - np.load(heights_path)[:, 0]
    )))
    assert seam == 0

    osm_path = ROOT / ".cache/osm/a34cccfeb0fa9cfd8466a8b1.json"
    elements = read(osm_path)["elements"]
    nodes = {item["id"]: item for item in elements if item["type"] == "node"}
    points = {key: project(node["lon"], node["lat"]) for key, node in nodes.items()}
    big_c = Point(points[2582763312])
    catalogue = read(DETAIL / "campus-photo-catalogue-expanded.json")["buildings"]
    receipt = read(DETAIL / "photo-reference/download-receipt.json")["records"]
    mapped = []
    for item in elements:
        tags = item.get("tags", {})
        if not tags or item["type"] == "relation":
            continue
        identity = item["type"][0] + str(item["id"])
        if item["type"] == "node":
            if domain.covers(Point(points[item["id"]])):
                mapped.append({"id": identity, "tags": tags})
            continue
        coords = [points[key] for key in item["nodes"] if key in points]
        if len(coords) < 2:
            continue
        line = LineString(coords)
        if not line.intersects(domain):
            continue
        record = {"id": identity, "tags": tags}
        if "highway" in tags:
            record["centerline_length_inside_m"] = round(line.intersection(domain).length, 2)
        if "building" in tags and len(coords) >= 4:
            record["footprint_inside_m2"] = round(Polygon(coords).intersection(domain).area, 2)
            record["native_owners"] = [f["owner"] for f in manifest["features"] if f["id"] == identity]
            record["catalogued_photo_entry"] = identity in catalogue
            record["official_receipt_matches"] = sum(identity in photo["features"] for photo in receipt)
        mapped.append(record)

    image = Image.open(OUT / "aerial.png").convert("RGBA")
    overlay = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(overlay)
    draw.polygon(TRACE, fill=(0, 210, 255, 32), outline=(0, 255, 255, 255), width=2)
    Image.alpha_composite(image, overlay).save(OUT / "aerial-outline.png")

    grade = {
        "feature_id": "n2582763312",
        "source_osm_sha256": digest(osm_path),
        "source_aerial_sha256": digest(OUT / "aerial.png"),
        "source_terrain_sha256": digest(heights_path),
        "artifact_sha256": digest(model),
        "tile_local_to_assembled_translation_m": next(t["translation_in_assembled_m"] for t in manifest["tiles"] if t["id"] == "r00_c10"),
        "tile_local_to_absolute_grid_translation_m": tile_origin,
        "assembled_origin_absolute_east_up_south_m": origin,
        "assembly_note": "The GLB already uses tile-local elevation relative to the manifest datum; add the tile translation directly for assembled metres.",
        "outline_pixels": TRACE,
        "outline_absolute_east_south_m": list(polygon.exterior.coords),
        "outline_east_south_bbox_size_m": [polygon.bounds[2] - polygon.bounds[0], polygon.bounds[3] - polygon.bounds[1]],
        "reference_projected_area_m2": polygon.area,
        "mesh_projected_area_m2": coverage,
        "osm_point_distance_to_outline_centroid_m": big_c.distance(polygon.centroid),
        "triangles": len(reopened.faces),
        "mesh_elevation_range_m": [float(world_faces[:, :, 1].min()), float(world_faces[:, :, 1].max())],
        "mesh_clearance_above_native_terrain_m": [min(gaps), max(gaps)],
        "native_projected_intersections": overlap,
        "candidate_clearance_above_native_grass_m": [min(grass_clearances), max(grass_clearances)],
        "adjacent_owner_boundary_building_meshes": boundary_building,
        "native_non_ground_triangle_counts": face_counts,
        "terrain_pairs": terrain_pairs,
        "shared_terrain_seam_max_delta_m": seam,
        "mapped_inventory": mapped,
    }
    (OUT / "measurements.json").write_text(json.dumps(grade, indent=2) + "\n")


if __name__ == "__main__":
    generate()
