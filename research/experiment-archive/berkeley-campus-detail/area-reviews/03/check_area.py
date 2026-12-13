"""Reopen only Area 03 native mesh payloads and compare roof observations."""
import base64
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
import trimesh

sys.path.insert(0, str(Path.cwd() / "research/berkeley/accuracy-pilot"))
from benchmark_native import geometry_columns
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parents[1]
BUILD = Path("build/berkeley-native-p516")
NATIVE = BUILD / "Roblox Studio/Campus"
PLACE = NATIVE / "Berkeley Campus - Streetscape.rbxlx"
MANIFEST = BUILD / "Rebuilt/geometry/manifest.json"
CONVERSION = NATIVE / "conversion.json"
MAP = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
FEATURE = "w35894521"

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def selected_payloads(path, keys):
    stack = []
    for event, element in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            stack.append(element)
            continue
        if element.tag == "Item":
            name = element.findtext('Properties/string[@name="Name"]', "")
            value = element.findtext('Properties/string[@name="Value"]')
            if value is not None and name.isdecimal() and stack[-2].attrib.get("class") == "Folder":
                pass
            else:
                if name in keys:
                    parts = [
                        (child.findtext('Properties/string[@name="Name"]'),
                         child.findtext('Properties/string[@name="Value"]'))
                        for child in element.findall("Item")
                    ]
                    yield name, base64.b64decode("".join(value for _, value in sorted(parts)), validate=True)
                    keys.remove(name)
                    if not keys:
                        return
                element.clear()
                stack[-2].remove(element)
        stack.pop()
    if keys:
        raise ValueError(f"Missing native payloads: {keys}")

def model(triangles):
    vertices = triangles.reshape(-1, 3)
    return trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)

def stats(predicted, observed):
    hit = np.isfinite(predicted)
    error = np.abs(predicted[hit] - observed[hit])
    return dict(eligible=len(observed), hit=int(hit.sum()),
                mae_m=float(np.mean(error)), p90_m=float(np.quantile(error, .9)),
                within_0_5m=int((error <= .5).sum()))

def main():
    area = next(entry for entry in read(OUT.parent / "assignments.json") if entry["id"] == "03")
    manifest = read(MANIFEST)
    conversion = read(CONVERSION)
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    scale = conversion["metersPerStud"]
    tiles = {tile["id"]: tile for tile in manifest["tiles"] if tile["id"] in area["tiles"]}
    entries = [entry for entry in conversion["meshes"] if
               re.match(r"^(?:Collision-)?r00_c0[678]_", entry["node"])]
    payloads = dict(selected_payloads(PLACE, {entry["key"] for entry in entries}))
    by_node = defaultdict(list)
    for entry in entries:
        positions = geometry_columns(entry, payloads[entry["key"]])[0]
        triangles = (positions.astype(float) + entry["center"]) * scale + origin
        by_node[entry["node"]].append(triangles)
    triangles = {name: np.concatenate(parts) for name, parts in by_node.items()}

    osm = read(MAP)["elements"]
    nodes = {item["id"]: item for item in osm if item["type"] == "node"}
    ways = {f'w{item["id"]}': item for item in osm if item["type"] == "way"}
    grid = Grid(manifest["bounds_wsen"])
    positions = {ident: tuple(map(float, grid.project(n["lon"], n["lat"]))) for ident, n in nodes.items()}
    footprints = {fid: Polygon([positions[ident] for ident in ways[fid]["nodes"]])
                  for fid in area["building_ids"]}
    labels = [n for n in nodes.values() if n.get("tags", {}).get("name")]
    buildings = {}
    for fid, footprint in footprints.items():
        entry = ways[fid]
        meshes = {name: len(tri) for name, tri in triangles.items() if f"_{fid}_" in name}
        shell = np.concatenate([triangles[name] for name in meshes if not name.startswith("Collision-")])
        buildings[fid] = dict(
            tags=entry["tags"], meshes=meshes,
            centroid_lonlat=list(map(float, grid.lonlat(*footprint.centroid.coords[0]))),
            shell_height_range_m=[float(shell[:,:,1].min()), float(shell[:,:,1].max())],
            footprint_edge_distances_m={other: round(footprint.distance(poly), 2)
                                        for other, poly in footprints.items() if fid != other and footprint.distance(poly) < 12},
            nearby_named_nodes=[dict(osm_id=n["id"], tags=n["tags"], distance_m=round(footprint.distance(Point(positions[n["id"]])),2))
                                for n in labels if footprint.distance(Point(positions[n["id"]])) < 16],
            mapped_entrance_nodes=[dict(osm_id=n, tags=nodes[n]["tags"]) for n in set(entry["nodes"])
                                   if "entrance" in nodes[n].get("tags", {})])
    surroundings = {}
    woodland = []
    for way in ways.values():
        tags = way.get("tags", {})
        ids = way["nodes"]
        if len(ids) >= 4 and ids[0] == ids[-1] and (tags.get("natural") == "wood" or tags.get("landuse") == "forest"):
            woodland.append(Polygon([positions[ident] for ident in ids]).buffer(0))
    from shapely.ops import unary_union
    mapped_woodland = unary_union(woodland)
    for tile_id, tile in tiles.items():
        xmin, zmin, xmax, zmax = tile["bounds_east_south_m"]
        terrain = np.load(BUILD / "Rebuilt/geometry/terrain" / f"{tile_id}.npy")
        bounds = box(xmin, zmin, xmax, zmax)
        path_lengths = Counter()
        ground = model(np.concatenate([tri for name, tri in triangles.items() if name == f"{tile_id}_ground"]))
        paving = model(np.concatenate([tri for name, tri in triangles.items()
                                      if name.startswith((f"{tile_id}_concrete_",f"{tile_id}_asphalt_",f"{tile_id}_paved_"))]))
        stairs = []
        for fid, way in ways.items():
            tags = way.get("tags", {})
            kind = tags.get("highway")
            if not kind or len(way["nodes"]) < 2:
                continue
            line = LineString([positions[n] for n in way["nodes"]])
            shared = line.intersection(bounds).length
            if shared:
                path_lengths[kind] += shared
                if kind == "steps":
                    segment = line.intersection(bounds)
                    # Stations are 0.5 m apart and may also hit abutting paved surfaces.
                    xy = np.asarray([segment.interpolate(m).coords[0] for m in np.arange(.25, shared, .5)])
                    if len(xy):
                        pavement = mesh_heights(paving, xy)
                        terrain_y = mesh_heights(ground, xy)
                        delta = pavement-terrain_y
                    else:
                        delta = np.zeros(0)
                    stairs.append(dict(id=fid, length_in_tile_m=round(shared, 2), tags=tags,
                                       probes=len(xy), paired_hits=int(np.isfinite(delta).sum()),
                                       below_ground_by_more_than_5_cm=int((delta < -.05).sum())))
        render = {name: len(tri) for name, tri in triangles.items() if name.startswith(tile_id) and "_building" not in name}
        counts = Counter(n.get("tags", {}).get("natural") for n in nodes.values()
                         if n.get("tags", {}).get("natural") in ("tree", "tree_row") and bounds.covers(Point(positions[n["id"]])))
        surroundings[tile_id] = dict(
            terrain=dict(shape=terrain.shape, range_m=[float(np.nanmin(terrain)), float(np.nanmax(terrain))]),
            mapped_trees=counts["tree"], mapped_woodland_area_m2=round(bounds.intersection(mapped_woodland).area, 2),
            mesh_faces=render, mapped_stairs=stairs,
            mapped_highway_line_m={kind: round(length, 2) for kind, length in path_lengths.items()})

    target = {name: tri for name, tri in triangles.items() if f"_{FEATURE}_" in name}
    base = model(np.concatenate([tri for name, tri in target.items() if not name.startswith("Collision-")]))
    series = {}
    for role in ("primary", "reference"):
        path = Path(".cache/return-roofs-campus") / f"{FEATURE}-{role}.npy"
        cell = np.load(path)
        predicted = mesh_heights(base, cell[:, :2])
        y = cell[:, 2] + (0.01499176025390625 if role == "reference" else 0)
        series[role] = dict(source_sha256=digest(path), stats=stats(predicted, y),
                            source_y_quantiles=np.quantile(y, [0,.1,.5,.9,1]).tolist(),
                            source_y_counts_by_east_m={str(int(x)):np.round(y[np.floor(cell[:,0])==x],2).tolist()
                                                       for x in np.unique(np.floor(cell[:,0]))})
    summary = dict(place_sha256=digest(PLACE), map_sha256=digest(MAP), manifest_sha256=digest(MANIFEST),
                   checked_mesh_payloads=len(payloads), surroundings=surroundings, buildings=buildings,
                   scale_m_per_stud=scale, origin_east_up_south_m=origin.tolist(), tiles=tiles,
                   hills5_survey=series, hills5_meshes={name:dict(bounds=np.stack((tri.min((0,1)),tri.max((0,1)))).tolist(),
                                                                heights=np.unique(tri[:,:,1].round(5)).tolist())
                                                       for name,tri in target.items()})
    (OUT / "area-measurements.json").write_text(json.dumps(summary, indent=2) + "\n")

if __name__ == "__main__":
    main()
