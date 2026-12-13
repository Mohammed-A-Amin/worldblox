"""Read only selected native geometry chunks. Run from the repository root."""
import base64
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from shapely.geometry import LineString, Point, Polygon, box

from worldblox.grid import Grid

DETAIL = Path("build/berkeley-campus-detail")
OUT = DETAIL / "area-reviews/10"
NATIVE = Path("build/berkeley-native-p516")
PLACE_DIR = NATIVE / "Roblox Studio/Campus"
PLACE = next(PLACE_DIR.glob("*.rbxlx"))
OSM = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def native_blobs(keys, place=PLACE):
    """Stream XML and decode selected mesh folders only."""
    found = {}
    key = None
    parts = []
    for _, item in ET.iterparse(place, events=("end",)):
        if item.tag == "Properties":
            name = item.findtext('string[@name="Name"]')
            if name in keys:
                key, parts = name, []
            elif key and (value := item.findtext('string[@name="Value"]')):
                parts.append((name, value))
            item.clear()
        elif item.tag == "Item":
            if key and item.attrib["class"] == "Folder":
                found[key] = base64.b64decode("".join(value for _, value in sorted(parts)), validate=True)
                key = None
                if len(found) == len(keys):
                    break
            item.clear()
    assert found.keys() == keys
    return found


def load_mesh(entry, blob, origin, scale):
    count = entry["counts"][0]
    points = np.frombuffer(blob, "<f4", count * 3).reshape(-1, 3).astype(float)
    points = (points + entry["center"]) * scale + origin
    widths = (12, 12, 8, 4)
    offset = sum(n * width for n, width in zip(entry["counts"], widths))
    faces = np.frombuffer(blob, "<u2", offset=offset).reshape(-1, 3, len(entry["counts"]))[:, :, 0]
    return trimesh.Trimesh(points, faces, process=False)


def main():
    assignment = next(a for a in read(DETAIL / "area-reviews/assignments.json") if a["id"] == "10")
    ids, tiles = assignment["building_ids"], assignment["tiles"]
    manifest_path = NATIVE / "Rebuilt/geometry/manifest.json"
    manifest = read(manifest_path)
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    grid = Grid(manifest["bounds_wsen"])
    scale = manifest["meters_per_stud"]
    meta = read(PLACE_DIR / "conversion.json")["meshes"]
    local = [m for m in meta if m["node"].removeprefix("Collision-").startswith(tuple(tiles))]
    kinds = {"asphalt", "brick", "concrete", "pavers", "stone", "foliage"}
    selected = [
        m for m in local if m["node"].endswith("_clock")
        or m["node"].split("_")[2] in kinds
        or (m["node"].endswith("_building") and any(f"_{i}_" in m["node"] for i in ids))
    ]
    blobs = native_blobs({m["key"] for m in selected})
    meshes = {m["node"]: load_mesh(m, blobs[m["key"]], origin, scale) for m in selected}
    osm = read(OSM)["elements"]
    ways = {e["id"]: e for e in osm if e["type"] == "way"}
    nodes = {e["id"]: e for e in osm if e["type"] == "node"}
    relations = {e["id"]: e for e in osm if e["type"] == "relation"}

    def path(way):
        return [grid.project(nodes[i]["lon"], nodes[i]["lat"]) for i in way["nodes"] if i in nodes]

    map_buildings = [(w, Polygon(p)) for w in ways.values() if w.get("tags", {}).get("building") not in (None, "roof", "no")
                     and len(p := path(w)) >= 4 and p[0] == p[-1]]
    map_buildings.extend(
        (r, Polygon(path(ways[m["ref"]])))
        for r in relations.values() if r.get("tags", {}).get("building") not in (None, "no")
        for m in r["members"] if m["role"] == "outer" and m["ref"] in ways
        and len(path(ways[m["ref"]])) >= 4
    )
    baseline_path = DETAIL / "baseline-audit.json"
    audit = {r["id"]: r for r in read(baseline_path)["building_records"]}
    catalogue_path = DETAIL / "campus-photo-catalogue-expanded.json"
    catalogue = read(catalogue_path)["buildings"]
    receipt_path = DETAIL / "photo-reference/download-receipt.json"
    receipt = read(receipt_path)["records"]
    buildings = {}
    for ident in ids:
        match = [m for m in local if f"_{ident}_" in m["node"]]
        bounds = {name: mesh.bounds.tolist() for name, mesh in meshes.items() if f"_{ident}_" in name}
        object_id = int(ident[1:].split(".")[0])
        source = (ways if ident.startswith("w") else relations)[object_id]
        row = {"audit": audit[ident], "map_tags": source["tags"],
               "mapped_parent": catalogue[ident]["parent"], "native_nodes": [m["node"] for m in match],
               "native_shell_bounds_east_up_south_m": bounds,
               "photo_catalogue_candidates": len(catalogue[ident]["candidate_files"]),
               "official_photo_receipts": [{**p, "local_hash_matches": digest(receipt_path.parent / p["file"]) == p["image_sha256"]}
                                           for p in receipt if ident in p["features"] and p["status"] == "downloaded"]}
        if ident in {"w1321995816", "w263159512", "w1562322753"}:
            outline = Polygon(path(source))
            row["nearby_mapped_buildings"] = [
                {"id": f'{w["type"][0]}{w["id"]}', "name": w["tags"].get("name"), "distance_m": round(outline.distance(p), 2),
                 "overlap_fraction": round(outline.intersection(p if p.is_valid else p.buffer(0)).area / outline.area, 3)}
                for w, p in sorted(map_buildings, key=lambda item: outline.distance(item[1]))[:4]]
        buildings[ident] = row

    environment = {}
    for tile in (t for t in manifest["tiles"] if t["id"] in tiles):
        key = tile["id"]
        bounds = box(*tile["bounds_east_south_m"])
        terrain = np.load(NATIVE / f"Rebuilt/geometry/terrain/{key}.npy")
        routes = [{"id": f'{w["type"][0]}{w["id"]}', "tags": w["tags"], "coordinates_east_south_m": path(w)}
                  for w in ways.values() if w.get("tags", {}).get("highway") in
                  {"footway", "steps", "pedestrian", "path", "service"} and len(path(w)) >= 2
                  and bounds.intersection(LineString(path(w))).length > 0]
        tagged_stairs = [r for r in routes if r["tags"]["highway"] == "steps"]
        map_points = [(n, grid.project(n["lon"], n["lat"])) for n in nodes.values()
                      if n.get("tags", {}).get("natural") == "tree" or "entrance" in n.get("tags", {})]
        map_points = [n for n, (x, z) in map_points if bounds.covers(Point(x, z))]
        counts = Counter(m["node"].split("_")[2] for m in local if m["node"].startswith(key))
        local_meshes = {name.split("_")[2]: [] for name in meshes if name.startswith(key)}
        for name, mesh in meshes.items():
            if name.startswith(key) and (kind := name.split("_")[2]) in kinds:
                local_meshes[kind].append(mesh)
        foliage = trimesh.util.concatenate(local_meshes["foliage"])
        roofless_routes = [r for r in routes if r["tags"].get("location") != "roof"
                           and r["tags"].get("indoor") != "yes"]

        def probes(route):
            line = bounds.intersection(LineString(route["coordinates_east_south_m"]))
            return [point.coords[0] for t in (0.2, 0.5, 0.8)
                    if (point := line.interpolate(t, normalized=True)) is not None]

        def vertical_hits(mesh, points):
            if not len(points):
                return np.empty(0, dtype=bool)
            rays = np.array([(x, 300., z) for x, z in points])
            _, hits, _ = mesh.ray.intersects_location(rays, np.tile([0., -1., 0.], (len(rays), 1)),
                                                      multiple_hits=False)
            return np.isin(np.arange(len(rays)), hits)

        pavement = trimesh.util.concatenate([m for k in kinds - {"foliage"} for m in local_meshes.get(k, [])])
        path_points = [xy for r in roofless_routes if r["tags"]["highway"] != "steps" for xy in probes(r)]
        stair_points = [xy for r in roofless_routes if r["tags"]["highway"] == "steps" for xy in probes(r)]
        trees = [grid.project(n["lon"], n["lat"]) for n in map_points if n["tags"].get("natural") == "tree"]
        integrated_terrain = DETAIL / f"complete/Rebuilt/geometry/terrain/{key}.npy"
        environment[key] = {"terrain_posts": list(terrain.shape), "terrain_min_max_m": [float(terrain.min()), float(terrain.max())],
                            "candidate_terrain_matches_at_read_time": integrated_terrain.is_file() and
                            np.array_equal(terrain, np.load(integrated_terrain)),
                            "foliage_triangle_count": len(foliage.faces),
                            "foliage_bounds_east_up_south_m": foliage.bounds.tolist(),
                            "foliage_hits_on_mapped_tree_centers": [int(vertical_hits(foliage, trees).sum()), len(trees)],
                            "route_pavement_hits_and_total": [int(vertical_hits(pavement, path_points).sum()), len(path_points)],
                            "stair_pavement_hits_and_total": [int(vertical_hits(pavement, stair_points).sum()), len(stair_points)],
                            "native_ground_chunks": counts["ground"], "native_bark_chunks": counts["bark"],
                            "native_foliage_chunks": counts["foliage"], "native_pavement_chunks": {
                                kind: counts[kind] for kind in ("asphalt", "brick", "concrete", "pavers", "stone")},
                            "mapped_route_count_by_highway": dict(Counter(r["tags"]["highway"] for r in routes)),
                            "mapped_steps": tagged_stairs,
                            "mapped_tree_centers": sum(n["tags"].get("natural") == "tree" for n in map_points),
                            "mapped_entrance_ids": [n["id"] for n in map_points if "entrance" in n["tags"]]}

    clock_entry = next(m for m in selected if m["node"].endswith("_clock"))
    clock = meshes[clock_entry["node"]]
    diameters = []
    planes = []
    for solid in clock.split(only_watertight=False):
        v = solid.vertices
        assert len(solid.faces) == 46
        axis = np.linalg.svd(v[:, [0, 2]] - v[:, [0, 2]].mean(axis=0))[2][0]
        horizontal = v[:, [0, 2]] @ axis
        diameters.append([float(np.ptp(horizontal)), float(np.ptp(v[:, 1]))])
        planes.append({"center_east_up_south_m": solid.bounds.mean(axis=0).tolist(),
                       "tangent_east_south": axis.tolist()})
    assert len(diameters) == 4
    report = {"covered_ids": ids, "tile_ids": tiles, "buildings": buildings, "environment": environment,
              "clock": {"node": clock_entry["node"], "mesh_key": clock_entry["key"],
                        "native_blob_sha256": __import__("hashlib").sha256(blobs[clock_entry["key"]]).hexdigest(),
                        "face_diameters_horizontal_vertical_m": diameters, "planes": planes},
              "source_sha256": {str(p): digest(p) for p in (PLACE, manifest_path, OSM, baseline_path,
                                                            catalogue_path, receipt_path)},
              "assembly_origin_east_up_south_m": origin.tolist(), "meters_per_stud": scale,
              "mesh_payloads_decoded": len(blobs)}
    (OUT / "native-readback.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Reviewed {len(ids)} IDs, {len(tiles)} tiles, and {len(blobs)} selected mesh payloads.")
    print("Native diameters in metres:", diameters)


if __name__ == "__main__":
    main()
