"""Read frozen map and selected P516 native mesh chunks to audit Area 08."""
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import mmap
from pathlib import Path
import re

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from worldblox.terrain import TerrainFaces


NATIVE = Path("build/berkeley-native-p516")
DETAIL = Path("build/berkeley-campus-detail")
OUTPUT = Path(__file__).resolve().parent
TILES = ("r01_c09", "r01_c10")
GEOMETRY = Path("Rebuilt/geometry")
MAP = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
CAMPUS = NATIVE / "Roblox Studio/Campus"
SURFACES = {"asphalt", "concrete", "gravel", "grass", "ground"}


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def unpack(place, record, origin, scale):
    marker = f'<string name="Name">{record["key"]}</string></Properties>'.encode()
    start = place.find(marker)
    assert start >= 0, record["key"]
    end = place.find(b"</Item></Item>", start) + len(b"</Item></Item>")
    payload = base64.b64decode(b"".join(re.findall(b'<string name="Value">([^<]+)</string>', place[start:end])))
    vertices, normals, uvs, *colors = record["counts"]
    offset = 12 * (vertices + normals) + 8 * uvs + 4 * sum(colors)
    points = np.frombuffer(payload, "<f4", count=3 * vertices).reshape(-1, 3)
    indices = np.frombuffer(payload, "<u2", offset=offset).reshape(record["faces"], 3, 4 if colors else 3)
    positions = (points.astype(float) + record["center"]) * scale + origin
    return positions[indices[:, :, 0]], sha256(payload).hexdigest()


def vertical_hits(triangles, xy):
    a, b, c = triangles.transpose(1, 0, 2)
    dx, dz = (b - a).T[[0, 2]]
    ex, ez = (c - a).T[[0, 2]]
    cross = dx * ez - dz * ex
    valid = np.abs(cross) > 1e-9
    x, z = xy
    u = ((x - a[:, 0]) * ez - (z - a[:, 2]) * ex) / np.where(valid, cross, 1)
    v = (dx * (z - a[:, 2]) - dz * (x - a[:, 0])) / np.where(valid, cross, 1)
    hit = valid & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    return (a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1]))[hit]


def run():
    manifest = read_json(NATIVE / GEOMETRY / "manifest.json")
    metadata = read_json(CAMPUS / "conversion.json")
    bounds = {tile["id"]: tile["bounds_east_south_m"] for tile in manifest["tiles"] if tile["id"] in TILES}
    origin = manifest["assembled_origin_east_up_south_m"]
    scale = metadata["metersPerStud"]
    west, south, east, north = manifest["bounds_wsen"]

    def project(node):
        return ((node["lon"] - west) * manifest["width_m"] / (east - west),
                (north - node["lat"]) * manifest["height_m"] / (north - south))

    expected_map_hash = next(v for k, v in read_json(NATIVE / GEOMETRY / "sources.json")["map"]["responses_sha256"].items() if "/map.json?" in k)
    assert digest(MAP) == expected_map_hash
    features = read_json(MAP)["elements"]
    nodes = {node["id"]: node for node in features if node["type"] == "node"}
    meshes = defaultdict(list)
    payload_hashes = {}
    mesh_counts = defaultdict(Counter)
    with (CAMPUS / metadata["place"]).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as place:
        for record in metadata["meshes"]:
            tile, material = record["node"][:7], record["node"][8:].split("_")[0]
            if tile not in TILES:
                continue
            mesh_counts[tile][material] += record["faces"]
            if material in SURFACES and material != "grass":
                triangles, payload_hashes[record["key"]] = unpack(place, record, origin, scale)
                meshes[tile, material].append(triangles)
    meshes = {key: np.concatenate(values) for key, values in meshes.items()}
    terrain = {tile: np.load(NATIVE / GEOMETRY / "terrain" / (tile + ".npy")) for tile in TILES}
    grid = {tile: TerrainFaces(bounds[tile], terrain[tile]) for tile in TILES}
    seam = float(np.max(np.abs(terrain[TILES[0]][:, -1] - terrain[TILES[1]][:, 0])))
    inventory = defaultdict(list)
    routes = []
    charger_anchors = []
    solar_canopies = []
    for feature in features:
        tags = feature.get("tags", {})
        if not tags:
            continue
        way = feature.get("nodes")
        if way:
            points = [project(nodes[key]) for key in way]
            area = way[0] == way[-1] and any(key in tags for key in ("building", "building:part", "amenity", "natural", "landuse", "leisure", "power"))
            shape = Polygon(points) if area else LineString(points)
            if not shape.is_valid:
                continue
        elif feature["type"] == "node":
            shape = Point(project(feature))
            area = False
        else:
            continue
        for tile in TILES:
            clipped = shape.intersection(box(*bounds[tile]))
            if clipped.is_empty:
                continue
            entry = dict(id=feature["type"][0] + str(feature["id"]), tags=tags)
            if way:
                entry["area_m2" if area else "length_m"] = clipped.area if area else clipped.length
            inventory[tile].append(entry)
            if tags.get("generator:method") == "photovoltaic" and area:
                solar_canopies.append(dict(id=entry["id"], tile=tile, area_m2=clipped.area,
                                           outline_east_south_m=list(clipped.exterior.coords)))
            if tags.get("amenity") == "charging_station" and not way:
                xy = np.asarray(shape.coords[0])
                ground = float(grid[tile].height(xy[None])[0])
                asphalt = vertical_hits(meshes[tile, "asphalt"], xy)
                top = float(max(asphalt)) if len(asphalt) else None
                terrain_up = ground if top is None else top
                regional = np.array([xy[0], terrain_up, xy[1]])
                charger_anchors.append(dict(id=entry["id"], tile=tile,
                                            lon_lat=[feature["lon"], feature["lat"]],
                                            ground_up_m=ground, asphalt_up_m=top,
                                            regional_east_up_south_m=regional.tolist(),
                                            assembled_m=(regional - origin).tolist(),
                                            assembled_studs=((regional - origin) / scale).tolist()))
            if not way or "highway" not in tags or clipped.length < 0.01:
                continue
            lines = [clipped] if clipped.geom_type == "LineString" else [line for line in clipped.geoms if line.geom_type == "LineString"]
            counts = Counter()
            samples = []
            for line in lines:
                for fraction in (np.arange(math.ceil(line.length)) + 0.5) / math.ceil(line.length):
                    xy = np.asarray(line.interpolate(fraction, normalized=True).coords[0])
                    ground = float(grid[tile].height(xy[None])[0])
                    materials = {}
                    for material in ("asphalt", "concrete", "gravel"):
                        if (tile, material) in meshes:
                            hits = vertical_hits(meshes[tile, material], xy)
                            if len(hits):
                                materials[material] = round(float(max(hits) - ground), 5)
                    counts.update(materials.keys() or ["no_surface_hit"])
                    samples.append(dict(east_south_m=xy.tolist(), terrain_up_m=ground, surface_delta_m=materials))
            routes.append(dict(tile=tile, id=entry["id"], highway=tags["highway"], length_m=clipped.length,
                               counts=counts, samples=samples))
    result = dict(map_sha256=expected_map_hash, packed_mesh_sha256=payload_hashes,
                  transform=dict(axes=manifest["axes"], assembled_origin_east_up_south_m=origin, meters_per_stud=scale,
                                 tile_bounds_east_south_m=bounds),
                  terrain={tile: dict(shape=list(y.shape), minimum_m=float(y.min()), maximum_m=float(y.max()),
                                      native_sha256=digest(NATIVE / GEOMETRY / "terrain" / (tile + ".npy")),
                                      complete_sha256=digest(DETAIL / "complete" / GEOMETRY / "terrain" / (tile + ".npy")))
                           for tile, y in terrain.items()},
                  joint=dict(posts=len(terrain[TILES[0]]), max_abs_vertical_delta_m=seam),
                  mesh_face_counts=mesh_counts, map_inventory=inventory, routes=routes)
    for canopy in solar_canopies:
        shape = Polygon(canopy["outline_east_south_m"])
        distances = [(shape.distance(Point(anchor["regional_east_up_south_m"][::2])), anchor["id"])
                     for anchor in charger_anchors]
        canopy["distance_to_charger_m"] = dict((key, distance) for distance, key in distances)
        canopy["closest_charger_id"] = min(distances)[1]
    anchors = dict(id="area08-foothill-ev-anchor-candidate", status="placement evidence only",
                   source_urls=["https://pt.berkeley.edu/ev-charging", "https://beamforall.com/1965-2/"],
                   map_sha256=expected_map_hash, canopy_plan_candidates=solar_canopies,
                   transform=result["transform"], anchors=charger_anchors)
    assert len(charger_anchors) == 2
    (OUTPUT / "foothill-ev-anchors.json").write_text(json.dumps(anchors, indent=2) + "\n")
    (OUTPUT / "area-probes.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
