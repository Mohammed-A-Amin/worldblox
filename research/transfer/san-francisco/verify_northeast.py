"""Verify native northeastern San Francisco district geometry against its frozen map inputs."""

import argparse
import base64
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import box

from verify_district_terrain import child, item_name
from worldblox.grid import Grid
from worldblox.mapdata import load_map


DISTRICTS = [f"x{x}_z{z}" for x in (16, 17, 18) for z in (6, 7, 8)]


def road_samples(grid, scenery):
    """Choose a centerline midpoint on the longest clipped line per source way and district."""
    samples = []
    for feature in scenery.features:
        if feature.kind not in {"road", "bridge"} or feature.centerline is None:
            continue
        line = feature.centerline.intersection(grid.polygon)
        lines = [p for p in shapely.get_parts(line) if p.geom_type == "LineString" and p.length >= 2]
        if lines:
            longest = max(lines, key=lambda piece:piece.length)
            pt = longest.interpolate(.5, normalized=True)
            samples.append((feature.id, feature.kind, feature.material, pt.x, pt.y, longest.length))
    return samples


def native_probe(directory, grid, frame, record, samples):
    """Query the packed native triangles in plan view, preserving the mapped pavement material."""
    with subprocess.Popen(["zstd", "-dcq", "--", directory/"place.rbxlx.zst"], stdout=subprocess.PIPE) as proc:
        doc = ET.parse(proc.stdout).getroot()
        if proc.wait():
            raise ValueError(f"Bad district archive {directory.name}")
    preview = child(child(doc, "ReplicatedStorage"), "WorldbloxPreview")
    manifest = json.loads(child(preview, "manifest").findtext("Properties/string[@name='Value']"))
    groups = {item_name(i):i for i in child(preview,"Geometry").iterfind("Item")}
    materials = {s[2] for s in samples}
    horizontal = defaultdict(list)
    scale = record["meters_per_stud"]
    origin_lonlat = frame.lonlat(*np.asarray(record["shared_origin_studs"])[[0,2]]*scale)
    origin = np.asarray(grid.project(*origin_lonlat))
    for mesh in manifest["meshes"]:
        match = re.fullmatch(r"r\d+_c\d+_([a-zA-Z_]+)_\d+", mesh["node"])
        if not match or match[1] not in materials:
            continue
        pieces = sorted(groups[mesh["key"]].iterfind("Item"), key=item_name)
        packed = base64.b64decode("".join(i.findtext("Properties/string[@name='Value']") for i in pieces),validate=True)
        counts = mesh["counts"]
        vertices = np.frombuffer(packed, dtype="<f4", count=counts[0]*3).reshape(-1,3)
        xyz = (vertices+mesh["center"])*scale
        offset = sum(a*b for a,b in zip(counts,[12,12,8,4]))
        faces = np.frombuffer(packed, dtype="<u2",offset=offset).reshape(mesh["faces"],3,len(counts))[:,:,0]
        tri = xyz[:,[0,2]][faces]+origin
        uv,uw = tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
        # In east, south projection, native upward-facing winding has negative signed area.
        top = uv[:,0]*uw[:,1] - uv[:,1]*uw[:,0] < -1.e-8
        if top.any():
            horizontal[match[1]].append(tri[top])
    picked = []
    for material in materials:
        same = [row for row in samples if row[2]==material]
        points = shapely.points([(row[3],row[4]) for row in same])
        tris = horizontal[material]
        matches = set()
        if tris:
            tree = shapely.STRtree(shapely.polygons(np.concatenate(tris)))
            query_indices, _ = tree.query(points,predicate="intersects")
            matches.update(query_indices)
        for i,row in enumerate(same):
            picked.append(dict(way=row[0],kind=row[1],material=material,segment_length_m=row[-1],
                               district=directory.name,hit=i in matches,
                               longitude_latitude=list(grid.lonlat(row[3],row[4]))))
    return picked


def report(city, cache):
    frame = Grid(json.loads((city/"selection.json").read_bytes())["frame_bounds_wsen"])
    components, raw_ids, parents, pavement = set(), set(), set(), Counter()
    counts = Counter()
    road_results = []
    bounds = []
    for ident in DISTRICTS:
        folder = city/"districts"/ident
        record = json.loads((folder/"district.json").read_bytes())
        grid = Grid(record["bounds_wsen"])
        bounds.append(box(*grid.bounds))
        selected = json.loads((folder/"building-ids.json").read_bytes())
        evidence = json.loads((folder/"Generation evidence.json").read_bytes())
        src = json.loads((folder/"sources.json").read_bytes())["map"]
        building_parent = src["building_parent_ids"]
        counts["district_component_appearances"] += len(selected)
        components.update(selected)
        raw_ids.update(re.match(r"^[wr]\d+",s)[0] for s in selected)
        parents.update(re.match(r"^[wr]\d+",building_parent[s])[0] for s in selected if s in building_parent)
        for key in ("tiles","facade_modules","unsupported_facade_modules","openings"):
            counts[key] += record[key]
        counts["district_appearances_with_mapped_height_or_levels"] += evidence["map_inputs"]["features_with_mapped_height"]
        for key in ("shared_terrain_edges_checked","shared_edges_with_paved_surfaces","paved_surface_unmatched_seam_area_m2"):
            counts[key] += evidence["tile_checks"][key]
        pavement.update(src["scenery_counts"])
        _, scenery, _ = load_map(grid, cache/"osm")
        samples = road_samples(grid,scenery)
        road_results.extend(native_probe(folder,grid,frame,record,samples))
    # A way may cross district boundaries. Select its longest available segment without using the hit outcome.
    per_way = {}
    for row in road_results:
        previous = per_way.get(row["way"])
        if previous is None or row["segment_length_m"] > previous["segment_length_m"]:
            per_way[row["way"]] = row
    by_kind = {}
    for kind in ("road","bridge"):
        rows = [r for r in per_way.values() if r["kind"]==kind]
        by_kind[kind] = {"probed_unique_ways":len(rows), "midpoints_over_same_material_triangle":sum(r["hit"] for r in rows)}
    seams = json.loads((city/"northeast-terrain-seams.json").read_bytes())
    assert seams["selected_ids"]==DISTRICTS and seams["decoded_districts"]==len(DISTRICTS)
    return {"scope":"Nine stock 640 m district rectangles in northeast SF, x16 through x18 and z6 through z8",
            "districts":DISTRICTS, "bounds_wsen":list(shapely.union_all(bounds).bounds),
            "compiler_receipt_totals":dict(counts), "unique_compiler_component_labels":len(components),
            "unique_native_osm_building_or_part_ids":len(raw_ids), "extra_osm_parents_represented_by_parts":len(parents-raw_ids),
            "mapped_feature_appearances_by_kind":dict(pavement), "road_probe_results_by_kind":by_kind,
            "all_road_probe_district_occurrences":len(road_results),
            "unmatched_road_midpoints":[row for row in per_way.values() if not row["hit"]],
            "road_test":"One midpoint per unique original road or bridge way with at least a 2 m centerline segment in a district. Choose the longest available clipped segment. A hit is an upward-facing triangle of the same mapped pavement material directly under its plan position. This tests horizontal presence, not vertical clearance, width, consecutive path coverage, or the identity of overlapping pavement.",
            "terrain":{"mean_seam_error_m":seams["mean_absolute_difference_m"],"max_seam_error_m":seams["max_vertical_difference_m"],
                       "neighbor_pairs":seams["neighbor_pairs"],"posts_compared":seams["posts_compared"],"ground_chunks":seams["ground_chunks_decoded"]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    findings=report(args.city,args.cache)
    args.output.write_text(json.dumps(findings,indent=2)+"\n")
    print(json.dumps(findings["road_probe_results_by_kind"],indent=2))
