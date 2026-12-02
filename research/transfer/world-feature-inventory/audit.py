"""Inventory outdoor point and way tags inside an exported region using its pinned snapshot."""

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon

from worldblox.grid import Grid
from worldblox.mapdata import _outdoor, load_map

CATEGORIES = ["aeroway", "amenity", "barrier", "boundary", "building", "building:part", "craft", "emergency", "geological", "highway", "historic", "information", "landuse", "leisure", "man_made", "military", "natural", "office", "place", "power", "public_transport", "railway", "shop", "sport", "tourism", "traffic_calming", "water", "waterway"]


def audit(folder, categories=CATEGORIES):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    src = json.loads((folder / "sources.json").read_bytes())["map"]["responses_sha256"]
    grid = Grid(manifest["bounds_wsen"])
    data = {}
    for url, digest in src.items():
        raw = (
            Path(".cache/osm") / (sha256(url.encode()).hexdigest()[:24] + ".json")
        ).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(url)
        data.update({(e["type"], e["id"]): e for e in json.loads(raw)["elements"]})
    coords = {
        i: grid.project(e["lon"], e["lat"])
        for (kind, i), e in data.items()
        if kind == "node"
    }
    buildings, scenery, parsed = load_map(grid, Path(".cache/osm"))
    assert parsed["responses_sha256"] == src
    roles = defaultdict(set)
    for f in scenery.features:
        roles[f.id.split(":")[0]].add(f.kind)
    for fid, _, _ in buildings:
        roles[re.split(r"[.:]", fid)[0]].add("building")
    for feature in manifest["features"]:
        for piece in feature["pieces"]:
            for d in piece.get("mapped_doors", []):
                roles["n" + str(d["osm_node"])].add("door")
    counts = defaultdict(Counter)
    for (kind, i), e in data.items():
        tags = e.get("tags", {})
        if kind not in ("node", "way") or not _outdoor(tags) or not tags:
            continue
        keys = [k for k in categories if k in tags]
        if not keys:
            continue
        if kind == "node":
            geom = Point(coords[i])
        else:
            points = [coords[j] for j in e["nodes"] if j in coords]
            if len(points) != len(e["nodes"]) or len(points) < 2:
                continue
            geom = (
                Polygon(points)
                if len(points) >= 4 and points[0] == points[-1]
                else LineString(points)
            )
        if not grid.polygon.intersects(geom):
            continue
        routed = (
            "+".join(sorted(roles[kind[0] + str(i)])) or "no stand-alone parser role"
        )
        for k in keys:
            counts[f"{kind} {k}={tags[k]}"][routed] += 1
    return {
        "bounds_wsen": grid.bounds,
        "source_responses": src,
        "tag_inventory": dict(sorted(counts.items())),
    }


if __name__ == "__main__":
    out = {
        k: audit(Path("build/global-feature-inventory") / k)
        for k in ["berkeley", "nairobi"]
    }
    Path(__file__).with_name("inventory.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    for k, result in out.items():
        items = [
            (sum(c.values()), tag)
            for tag, c in result["tag_inventory"].items()
            if "no stand-alone parser role" in c
        ]
        print(k, sorted(items, reverse=True)[:35])
