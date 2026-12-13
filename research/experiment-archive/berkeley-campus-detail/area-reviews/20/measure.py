"""Selective offline P516 mesh inventory and Bancroft Steps surface readback."""
import base64
from collections import defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from benchmark_native import geometry_columns
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
DETAIL = OUT.parents[1]
NATIVE = ROOT / "build/berkeley-native-p516"
STUDIO = NATIVE / "Roblox Studio/Campus"
def read(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

def selected_geometry(path, entries, origin, scale):
    """Keep only requested mesh payload chunks while streaming the place XML."""
    stack = []
    for event, element in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            stack.append(element)
            continue
        if element.tag == "Item":
            name = element.findtext('Properties/string[@name="Name"]', "")
            if name in entries:
                children = sorted((c.findtext('Properties/string[@name="Name"]'),
                                   c.findtext('Properties/string[@name="Value"]'))
                                  for c in element.findall("Item"))
                raw = base64.b64decode("".join(value for _, value in children), validate=True)
                entry = entries[name]
                pts, *_ = geometry_columns(entry, raw)
                yield entry["node"], (pts.astype(float) + entry["center"]) * scale + origin, sha256(raw).hexdigest()
            # Geometry payload chunk items have a Value and no descendant Item.
            # Preserve those until their immediate parent closes.
            if len(stack) > 1 and (name.startswith("mesh_") or
                                   element.find('Properties/string[@name="Value"]') is None):
                stack[-2].remove(element)
        stack.pop()

def height(triangles, xz):
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b-a, c-a
    det = u[:,0]*v[:,2] - u[:,2]*v[:,0]
    keep = np.abs(det) > 1e-10
    a, u, v, det = a[keep], u[keep], v[keep], det[keep]
    ys = []
    for point in xz:
        dx, dz = (point-a[:,[0,2]]).T
        s = (dx*v[:,2] - dz*v[:,0])/det
        t = (u[:,0]*dz - u[:,2]*dx)/det
        hit = (s>=-1e-6) & (t>=-1e-6) & (s+t<=1+1e-6)
        ys.append(float(np.max(a[hit,1]+s[hit]*u[hit,1]+t[hit]*v[hit,1])) if hit.any() else None)
    return ys

assignment = next(a for a in read(OUT.parent / "assignments.json") if a["id"] == "20")
tiles, ids = assignment["tiles"], assignment["building_ids"]
manifest_path = NATIVE / "Rebuilt/geometry/manifest.json"
manifest = read(manifest_path)
baseline = read(DETAIL / "baseline-audit.json")
catalog = read(DETAIL / "campus-photo-catalogue-expanded.json")
photos = read(DETAIL / "photo-reference/download-receipt.json")["records"]
map_path = ROOT / ".cache/osm/a34cccfeb0fa9cfd8466a8b1.json"
assert digest(map_path) in catalog["map_sha256"].values()
elements = read(map_path)["elements"]
osm = {(e["type"][0], e["id"]): e for e in elements}
grid = Grid(manifest["bounds_wsen"])
coords = {e["id"]: tuple(map(float, grid.project(e["lon"], e["lat"])))
          for e in elements if e["type"] == "node"}
areas = {tile.key: tile.polygon for tile in grid.tiles() if tile.key in tiles}
origin = np.array(manifest["assembled_origin_east_up_south_m"])
metadata = read(STUDIO / "conversion.json")
pattern = re.compile(r"^(r\d+_c\d+)_(r\d+\.\d+|w\d+)_")
shell_nodes = defaultdict(set)
groups = defaultdict(list)
entries = {}
for entry in metadata["meshes"]:
    node = entry["node"]
    match = pattern.match(node)
    if match and match[2] in ids:
        shell_nodes[match[2]].add(node)
    if any(node.startswith(tile + "_") for tile in tiles) and match is None:
        entries[entry["key"]] = entry

place = next(STUDIO.glob("*.rbxlx"))
blobs = {}
for node, triangles, checksum in selected_geometry(place, entries, origin, metadata["metersPerStud"]):
    groups[node].append(triangles)
    blobs.setdefault(node, []).append(checksum)
assert sum(map(len, groups.values())) == len(entries)
meshes = {node: np.concatenate(parts) for node, parts in groups.items()}

buildings = []
footprints = {}
for fid in ids:
    element = osm[fid[0], int(fid[1:].split(".")[0])]
    if fid[0] == "w":
        polygon = Polygon([coords[n] for n in element["nodes"]])
        if polygon.is_valid and polygon.area > 0:
            footprints[fid] = polygon
    raw = next(b for b in baseline["building_records"] if b["id"] == fid)
    image_candidates = catalog["buildings"].get(fid, {})
    building = dict(raw, osm_tags=element["tags"], exported_visual_nodes=sorted(shell_nodes[fid]),
                    catalogue_fields=sorted(image_candidates),
                    catalogue_screened_stations=len(image_candidates.get("camera_screened_stations", [])),
                    official_photo_candidates=[p["url"] for p in photos if fid in p["features"]])
    buildings.append(building)

routes = defaultdict(list)
entrances = defaultdict(list)
trees = defaultdict(list)
for e in elements:
    tags = e.get("tags", {})
    if e["type"] == "way" and tags.get("highway") and len(e["nodes"]) >= 2:
        line = LineString([coords[n] for n in e["nodes"]])
        for tile, area in areas.items():
            if line.intersection(area).length > 0:
                routes[tile].append(dict(id="w"+str(e["id"]), name=tags.get("name"),
                                         road_type=tags["highway"], steps=tags.get("step_count"),
                                         surface=tags.get("surface")))
    if e["type"] == "node" and ("entrance" in tags or tags.get("natural") == "tree"):
        point = Point(coords[e["id"]])
        for tile, area in areas.items():
            if area.covers(point):
                target = entrances if "entrance" in tags else trees
                target[tile].append(dict(id="n"+str(e["id"]), xy=list(point.coords[0]), tags=tags))

grounds = {}
for tile in tiles:
    local = {n:m for n,m in meshes.items() if n.startswith(tile+"_")}
    ground = local[tile+"_ground"]
    grounds[tile] = dict(ground_elevation_range_m=[float(ground[:,:,1].min()), float(ground[:,:,1].max())],
                         surface_triangle_counts={n:len(m) for n,m in local.items()},
                         mapped_routes=routes[tile], mapped_entrances=entrances[tile], osm_tree_points=trees[tile])

write("inventory.json", dict(buildings=buildings, grounds=grounds))

stairs = {}
for number in [311861380,311861382]:
    e = osm["w",number]
    start, end = np.array([coords[e["nodes"][i]] for i in (0,-1)])
    direction = end-start
    length = np.linalg.norm(direction)
    axis = direction/length
    lateral = axis[::-1]*[-1,1]
    n = int(e["tags"]["step_count"])
    tile = next(k for k,a in areas.items() if a.covers(Point(start)))
    stations = np.r_[-0.25,-0.05,(np.arange(n)+0.5)*length/n, length+0.05,length+0.25]
    points = (start + stations[:,None,None]*axis + np.array([-.4,0,.4])[None,:,None]*lateral)
    result = {}
    for name, mesh in meshes.items():
        if name.startswith(tile+"_") and re.search(r"ground|asphalt|concrete|pavers",name):
            values = np.array(height(mesh, points.reshape(-1,2)), dtype=object).reshape(-1,3).tolist()
            if any(v is not None for row in values for v in row):
                result[name] = values
    stairs["w"+str(number)] = dict(tile=tile, start_east_south_m=start.tolist(),
        end_east_south_m=end.tolist(), axis=axis.tolist(), lateral=lateral.tolist(),
        step_count=n, length_m=float(length), lane_offsets_m=[-.4,0,.4], stations_m=stations.tolist(),
        points_east_south_m=points.tolist(), heights_m=result,
        mesh_chunk_sha256={name:blobs[name] for name in result})
write("bancroft-readback.json", dict(stairs=stairs, native_place_sha256=digest(place),
      manifest_sha256=digest(manifest_path), osm_sha256=digest(map_path),
      origin_east_up_south_m=origin.tolist(), meters_per_stud=metadata["metersPerStud"]))

# Data-only cut candidate. Sample P516 concrete instead of imposing a new tread profile.
target = "w311861380"
stair = stairs[target]
start = np.array(stair["start_east_south_m"])
axis = np.array(stair["axis"])
across = np.array(stair["lateral"])
length = stair["length_m"]
tread_count = stair["step_count"]
mids = (np.arange(tread_count)+.5)*length/tread_count
concrete = meshes["r04_c09_concrete_1"]
ground = meshes["r04_c09_ground"]
width = 1.70  # Existing procedural footprint from the trial ledger.
step = length/tread_count
deck_levels = np.array(height(concrete, start+mids[:,None]*axis))
assert len(np.unique(deck_levels)) == tread_count
station, offset = np.meshgrid(
    ((np.arange(tread_count)[:,None]+[.1,.4,.6,.9])*step).ravel(),
    width/2*np.array([-.88,-.56,0,.56,.88]),
)
station, offset = station.ravel(), offset.ravel()
test_points = start+station[:,None]*axis+offset[:,None]*across
test_ground = np.array(height(ground, test_points))
test_deck = np.array(height(concrete, test_points))
assert np.max(abs(test_deck-deck_levels[(station/step).astype(int)])) < 0.002

def cut_surface(s, lateral, old_ground, deck):
    # Feather inside the two landings to preserve both approach surfaces.
    blend = np.clip(np.minimum(s, length-s)/.08, 0, 1)
    blend *= np.clip((width/2+.36-abs(lateral))/.36, 0, 1)
    return old_ground - blend*np.maximum(0, old_ground-deck+.02)

new_ground = cut_surface(station, offset, test_ground, test_deck)
before = test_ground-test_deck
after = new_ground-test_deck
assert np.count_nonzero(before>.01) > 0
assert np.count_nonzero(after>.01) == 0
s_control, l_control = np.meshgrid([-0.15,-0.05,0,length,length+.05,length+.15], [-.4,0,.4])
assert np.all(cut_surface(s_control,l_control,1.,0.) == 1.)
assert np.all(cut_surface(mids,np.full_like(mids,1.22),1.,0.) == 1.)
patch = dict(
    feature=target, tile_id=stair["tile"], status="tested numerical specification; no edited GLB",
    source_native_place_sha256=digest(place), source_manifest_sha256=digest(manifest_path),
    source_osm_sha256=digest(map_path), source_mesh_chunk_sha256=stair["mesh_chunk_sha256"],
    roof_or_facade_effect="none; target ground surface only",
    transform=dict(frame="absolute metric east, up, south", origin_east_up_south_m=origin.tolist(),
        meters_per_stud=metadata["metersPerStud"], start_east_south_m=start.tolist(),
        longitudinal_axis_east_south=axis.tolist(), transverse_axis_east_south=across.tolist()),
    scope=dict(ground_node="r04_c09_ground", concrete_node="r04_c09_concrete_1",
        station_bounds_m=[0,length], half_width_m=width/2, lateral_feather_m=.36,
        inside_endpoint_feather_m=.08, target_clearance_m=.02,
        tile_boundary_clearance_m=float(LineString([start,start+length*axis]).distance(areas[stair["tile"]].boundary)-1.21),
        mapped_treads=tread_count, tread_profile_m=deck_levels.tolist(), tread_station_edges_m=np.linspace(0,length,tread_count+1).tolist()),
    integration="Constrain and retriangulate the existing ground locally at each tread break, mask edge and feather break. Apply only inside the mask. Use the same sampled concrete heights to verify the exported ground and collision. Reject if underside support, topology, pavement, or tile boundaries regress.",
    probes=dict(count=len(before), buried_threshold_m=.01,
        baseline_buried=int(np.count_nonzero(before>.01)), candidate_buried=int(np.count_nonzero(after>.01)),
        maximum_baseline_intrusion_m=float(before.max()), maximum_ground_lowering_m=float((test_ground-new_ground).max()),
        maximum_candidate_intrusion_m=float(after.max()), approach_control_count=s_control.size,
        outside_lateral_control_count=len(mids), baseline_concrete_probe_hits=len(test_deck)),
    probe_rows=np.column_stack([test_points,station,offset,test_deck,test_ground,new_ground]).tolist(),
    probe_row_columns=["east_m","south_m","station_m","offset_m","concrete_m","baseline_ground_m","candidate_ground_m"],
)
write("bancroft-terrain-cut.json", patch)
