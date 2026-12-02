"""Compile an experimental campus with mapped ground-level pedestrian passages."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import trimesh
from shapely.geometry import Point

from worldblox import build, mapdata

outdoor = mapdata._outdoor
load_map = build.load_map
build_building = build.build_building
passages = []
short_links = {}
round_turns = False


def is_passage(tags, include_steps=False):
    return (tags.get("tunnel") == "building_passage"
            and (tags.get("highway") in {"path", "footway", "pedestrian"} or (include_steps and tags.get("highway") == "steps"))
            and tags.get("level", "0") == tags.get("layer", "0") == "0"
            and outdoor({k: v for k, v in tags.items() if k != "tunnel"}))


def entrance_connections(cache, sources, scenery):
    """Match a passage end to a walking way ending at a mapped door on a building."""
    objects = {}
    for url, expected in sources["responses_sha256"].items():
        name = hashlib.sha256(url.encode()).hexdigest()[:24] + ".json"
        raw = (Path(cache) / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"OSM snapshot mismatch for {url}")
        objects.update({(e["type"], e["id"]): e for e in json.loads(raw)["elements"]})
    door_ids = {i for (kind, i), e in objects.items() if kind == "node"
                and e.get("tags", {}).get("entrance") in {"yes", "main", "secondary", "service"}
                and e["tags"].get("level","0") == "0" and outdoor(e["tags"])}
    on_wall = set()
    for (kind, _), way in objects.items():
        if kind == "way" and mapdata._building(way.get("tags", {})):
            on_wall.update(door_ids.intersection(way["nodes"]))
    ends = {}
    for f in passages:
        ns = objects["way",int(f.id[1:])]["nodes"]
        for n in (ns[0],ns[-1]):
            ends.setdefault(n, []).append(f.id)
    links = {}
    for g in scenery.features:
        if (g.kind != "road" or g.tags.get("highway") not in {"footway","path","pedestrian"}
                or not outdoor(g.tags) or g.tags.get("level","0") != "0" or g.tags.get("layer","0") != "0"):
            continue
        ns = objects["way",int(g.id[1:])]["nodes"]
        for start, end in ((ns[0],ns[-1]),(ns[-1],ns[0])):
            if end in on_wall:
                for fid in ends.get(start, ()):
                    links.setdefault(fid, []).append(g)
    return links


def load_passages(*args, include_steps=False, join_links=False, door_links=False, **kwargs):
    kwargs["building_passages"] = False  # Replay the experimental parser independently.
    with patch.object(mapdata, "_outdoor", lambda t: outdoor(t) or is_passage(t, include_steps)):
        buildings, scenery, sources = load_map(*args, **kwargs)
    passages[:] = [f for f in scenery.features if f.kind in {"road", "steps"} and is_passage(f.tags, include_steps)]
    short_links.clear()
    if join_links:
        for f in passages:
            ends = {f.centerline.coords[0], f.centerline.coords[-1]}
            short_links[f.id] = [
                g for g in scenery.features if g.kind == "road" and g is not f
                and g.tags.get("highway") in {"footway", "path", "pedestrian"}
                and g.tags.get("level", "0") == g.tags.get("layer", "0") == "0"
                and 0 < g.centerline.length <= 2 and ends.intersection((g.centerline.coords[0], g.centerline.coords[-1]))
            ]
    if door_links:
        for fid, links in entrance_connections(args[1], sources, scenery).items():
            known = {g.id for g in short_links.get(fid, [])}
            short_links.setdefault(fid, []).extend(g for g in links if g.id not in known)
    return buildings, scenery, sources


def build_with_passages(poly, tags, survey, *args, **kwargs):
    pieces, meta = build_building(poly, tags, survey, *args, **kwargs)
    if len(pieces) != 1 or pieces[0][0] != "building":
        return pieces, meta
    shell = pieces[0][1]
    cutters, records = [], []
    for f in passages:
        overlap = poly.intersection(f.centerline)
        if overlap.length < 1 or not shell.is_volume:
            continue
        shape = f.geometry.buffer(.10)
        used_links = []
        for link in short_links.get(f.id, []):
            if poly.covers(link.centerline):
                used_links.append(link.id)
                shape = shape.union(link.geometry.buffer(.10))
                if not round_turns:
                    continue
                # Flat-capped ribbons leave a notch on the outside of a turning junction.
                common = {link.centerline.coords[0],link.centerline.coords[-1]}.intersection(
                    (f.centerline.coords[0],f.centerline.coords[-1]))
                half_width = min(g.geometry.area / (2*g.centerline.length) for g in (f,link))
                for coord in common:
                    shape = shape.union(Point(coord).buffer(half_width+.10))
        cutter = mapdata._draped(shape, survey, 2.8, thickness=4)
        if cutter is None or not cutter.is_volume:
            continue
        # Inspect the complete overlapping shape before cutting through the exterior.
        intersection = trimesh.boolean.intersection([shell, cutter], engine="manifold")
        if intersection.is_empty or intersection.volume < 0.01:
            continue
        roof_xy = intersection.vertices[:, [0, 2]]
        origins = np.column_stack((roof_xy[:, 0], np.full(len(roof_xy), shell.bounds[1, 1]+1), roof_xy[:, 1]))
        hits, rays, _ = shell.ray.intersects_location(origins, [[0,-1,0]]*len(origins), multiple_hits=False)
        interior = np.array([poly.buffer(-.01).covers(Point(xy)) for xy in roof_xy])
        if any(interior) and (not set(np.flatnonzero(interior)).issubset(rays) or
                np.any(hits[interior[rays], 1] < survey.ground(*roof_xy[rays[interior[rays]]].T) + 3.0)):
            continue
        cutters.append(cutter)
        records.append(dict(way=f.id, approach_ways=used_links, covered_length_m=round(overlap.length, 2), estimated_ceiling_above_ground_m=2.8))
    if cutters:
        result = trimesh.boolean.difference([shell,*cutters],engine="manifold")
        if result.is_volume and len(result.faces)<=20000:
            _,dist,face = shell.nearest.on_surface(result.triangles_center)
            colors = shell.visual.face_colors[face].copy()
            colors[dist>.002] = [125,120,113,255]
            result.visual.face_colors = colors
            meta["pedestrian_passages"] = records
            pieces = [("building",result)]
    return pieces, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--covered-stairs", action="store_true")
    parser.add_argument("--short-links", action="store_true")
    parser.add_argument("--door-links", action="store_true")
    parser.add_argument("--round-turns", action="store_true")
    args, sys.argv[1:] = parser.parse_known_args()
    round_turns = args.round_turns
    from functools import partial
    with patch.object(build,"load_map",partial(load_passages, include_steps=args.covered_stairs, join_links=args.short_links, door_links=args.door_links)), patch.object(build,"build_building",build_with_passages):
        build.main()
