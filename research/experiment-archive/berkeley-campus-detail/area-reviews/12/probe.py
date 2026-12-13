"""Read the two P516 tiles and grade the archived North Stairs repair."""
import base64
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns, once, read
from tread_profile import fit
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid


OUT = Path(__file__).resolve().parent
NATIVE = Path("build/berkeley-native-p516")
DETAIL = Path("build/berkeley-campus-detail")
ARCHIVE = Path("build/campus-stair-closed-beds")
OSM = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
FLIGHT = Path("build/stair-survey-cells.json")
FEATURE = "w1013176568"
TILES = ("r02_c09", "r02_c10")
FLOOR_NAME = re.compile(r"_(ground|(?:asphalt|concrete|gravel|stone|pavers|brick|wood)_\d+)$")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def selected_blobs(path, keys):
    """Stream XML and decode only mesh keys in the selected conversion receipt."""
    stack = []
    for event, item in ET.iterparse(path, events=("start", "end")):
        if event == "start" and item.tag == "Item":
            stack.append(item)
        if event != "end" or item.tag != "Item":
            continue
        name = item.findtext('Properties/string[@name="Name"]')
        stack.pop()
        if name in keys:
            parts = children_by_name(item)
            payload = "".join(part.findtext('Properties/string[@name="Value"]')
                              for _, part in sorted(parts.items()))
            yield name, base64.b64decode(payload, validate=True)
        if not re.fullmatch(r"chunk_\d+", name or ""):
            # Keep only StringValue payload children until their blob folder closes.
            if item.attrib.get("class") != "StringValue" or name in keys:
                item.clear()
                if stack:
                    stack[-1].remove(item)


def soup(triangles):
    faces = np.arange(triangles.size // 3).reshape(-1, 3)
    return trimesh.Trimesh(vertices=triangles.reshape(-1, 3), faces=faces, process=False)


def archive_triangles(scene, origin, tiles):
    for name in scene.graph.nodes_geometry:
        if name[:7] in tiles and FLOOR_NAME.search(name):
            transform, geom = scene.graph[name]
            mesh = scene.geometry[geom]
            yield name, trimesh.transform_points(mesh.vertices, transform)[mesh.faces] + origin


def intersects(triangles, footprint):
    points = triangles[:, :, [0, 2]]
    min_x, min_z, max_x, max_z = footprint.bounds
    keep = ((points[:, :, 0].min(axis=1) <= max_x) &
            (points[:, :, 0].max(axis=1) >= min_x) &
            (points[:, :, 1].min(axis=1) <= max_z) &
            (points[:, :, 1].max(axis=1) >= min_z))
    return keep & np.isin(np.arange(len(points)), np.flatnonzero(keep)[
        shapely.intersects(shapely.polygons(points[keep]), footprint)])


def main():
    manifest = read(NATIVE / "Rebuilt/geometry/manifest.json")
    audit = read(DETAIL / "baseline-audit.json")
    place = once(NATIVE)
    assert digest(place) == audit["sha256"]
    catalogue = read(DETAIL / "campus-photo-catalogue-expanded.json")
    assert digest(OSM) in catalogue["map_sha256"].values()
    receipt = read(DETAIL / "photo-reference/download-receipt.json")
    conversion = read(place.parent / "conversion.json")
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    grid = Grid(manifest["bounds_wsen"])
    tiles = {t.key: t for t in grid.tiles() if t.key in TILES}
    records = read(OSM)["elements"]
    nodes = {row["id"]: row for row in records if row["type"] == "node"}
    ways = {f'w{row["id"]}': row for row in records if row["type"] == "way"}

    def line(fid):
        points = [nodes[ref] for ref in ways[fid]["nodes"]]
        return shapely.LineString(np.array(grid.project(
            [p["lon"] for p in points], [p["lat"] for p in points])).T)

    flight = next(row for row in read(FLIGHT) if row["feature"] == FEATURE)
    center = line(FEATURE)
    np.testing.assert_allclose(center.length, flight["length_m"], atol=1e-6)
    levels = fit(flight)
    corridor = center.buffer(flight["width_m"] / 2, cap_style="flat")
    assert tiles[TILES[0]].polygon.covers(corridor)
    metadata = {entry["key"]: entry for entry in conversion["meshes"]
                if entry["node"].lstrip().removeprefix("Collision-")[:7] in TILES}
    triangles = {}
    for key, payload in selected_blobs(place, metadata.keys()):
        entry = metadata[key]
        positions = geometry_columns(entry, payload)[0]
        triangles[key] = (positions.astype(float) + entry["center"]) * conversion["metersPerStud"] + origin
    assert triangles.keys() == metadata.keys(), metadata.keys() - triangles.keys()

    archived_manifest = read(ARCHIVE / "manifest.json")
    assert archived_manifest["bounds_wsen"] == manifest["bounds_wsen"]
    archived_tile = ARCHIVE / "tiles/r02_c09.glb"
    archived_record = next(row for row in archived_manifest["tiles"] if row["id"] == TILES[0])
    assert digest(archived_tile) == archived_record["sha256"]
    archived_origin = np.array(archived_manifest["assembled_origin_east_up_south_m"])
    offset = archived_origin + archived_record["translation_in_assembled_m"]
    archive_scene = trimesh.load_scene(archived_tile, process=False)
    historic = np.concatenate([tri[intersects(tri, corridor)]
                               for _, tri in archive_triangles(archive_scene, offset, TILES)])
    current = np.concatenate([triangles[k][intersects(triangles[k], corridor)]
                              for k, entry in metadata.items()
                              if entry["walkable"] and FLOOR_NAME.search(entry["node"])])

    step = center.length / len(levels)
    stations = (np.arange(len(levels))[:, None, None] +
                np.array([.2, .5, .8])[None, :, None]) * step
    stations = np.broadcast_to(stations, (len(levels), 3, 3)).ravel()
    middle = shapely.get_coordinates(shapely.line_interpolate_point(center, stations))
    delta = (shapely.get_coordinates(shapely.line_interpolate_point(center, stations + .01)) -
             shapely.get_coordinates(shapely.line_interpolate_point(center, stations - .01)))
    normal = delta[:, ::-1] * [-1, 1] / np.linalg.norm(delta, axis=1)[:, None]
    xy = middle + normal * np.tile([-.25, 0, .25], len(middle) // 3)[:, None] * flight["width_m"]
    expected = np.repeat(levels, 9)

    def grade(tri):
        height = mesh_heights(soup(tri), xy)
        hit = np.isfinite(height)
        error = np.abs(height[hit] - expected[hit])
        return dict(hits=int(hit.sum()), probes=len(xy), within_5cm=int((error <= .05).sum()),
                    mae_m=float(error.mean()), p90_m=float(np.quantile(error,.9)),
                    above_5cm=int(((height - expected) > .05).sum()))

    inventory = {}
    mapped = {}
    for tile_id, tile in tiles.items():
        footprint = tile.polygon
        materials = Counter()
        for key, entry in metadata.items():
            name = entry["node"]
            if name.startswith(tile_id):
                material = "building" if "building" in name else name[8:].rsplit("_", 1)[0] if name[-1].isdigit() else name[8:]
                materials[material] += len(triangles[key])
        local_ways = [fid for fid, way in ways.items()
                      if len(way["nodes"]) >= 2 and all(ref in nodes for ref in way["nodes"])
                      and {"highway", "building", "barrier", "leisure"} & way.get("tags", {}).keys()
                      and line(fid).intersects(footprint)]
        entrances = [f'n{nid}' for nid, row in nodes.items() if "entrance" in row.get("tags", {})
                     and footprint.covers(shapely.Point(*grid.project(row["lon"], row["lat"])))]
        ground = np.load(NATIVE / f"Rebuilt/geometry/terrain/{tile_id}.npy")
        assembled = DETAIL / f"complete/Rebuilt/geometry/terrain/{tile_id}.npy"
        newer = np.load(assembled) if assembled.exists() else None
        inventory[tile_id] = dict(native_triangle_counts=dict(materials),
                                  terrain_post_range_m=[float(ground.min()), float(ground.max())],
                                  terrain_post_shape=list(ground.shape),
                                  candidate_post_sha256=digest(assembled) if newer is not None else None,
                                  candidate_posts_identical=np.array_equal(ground, newer) if newer is not None else None,
                                  tile_bounds=list(tile.bounds))
        mapped[tile_id] = dict(ways={fid: ways[fid]["tags"] for fid in local_ways}, entrances=entrances)

    fid = "w1013176542"
    core = {entry["node"]: dict(faces=entry["faces"], extents_world_m=[
        triangles[key].min(axis=(0,1)).tolist(), triangles[key].max(axis=(0,1)).tolist()])
            for key, entry in metadata.items() if fid in entry["node"]}
    result = dict(native_place_sha256=digest(place), osm_sha256=digest(OSM),
                  decoded_chunks=len(triangles), tiles=inventory, mapped=mapped, structure=core,
                  photo_catalogue=catalogue["buildings"][fid],
                  official_receipt_records=[r for r in receipt["records"] if fid in r["features"]],
                  north_stairs=dict(native_p516=grade(current), archived_repair=grade(historic),
                      source_path=str(FLIGHT), source_sha256=digest(FLIGHT), area_id="12",
                      feature_id=FEATURE, tile_id=TILES[0], archived_tile_sha256=digest(archived_tile),
                      transform=dict(regional_origin_wsen=manifest["bounds_wsen"],
                                     assembled_to_regional_xyz_m=origin.tolist(),
                                     archived_tile_to_regional_xyz_m=offset.tolist(),
                                     native_studs_to_m=conversion["metersPerStud"]),
                      ordered_centerline_east_south_m=list(center.coords),
                      modeled_width_m=flight["width_m"],
                      station_edges_m=np.linspace(0, center.length, len(levels)+1).tolist(),
                      riser_top_elevations_navd88_m=levels.tolist(),
                      earthwork_scope=dict(bed_width_fraction=.96, bed_clearance_m=.09,
                                          lower_riser_extension_m=.04)))
    (OUT / "checks.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
