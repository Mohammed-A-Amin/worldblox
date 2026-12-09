"""Join campus photo leads to the frozen map features without treating leads as measurements."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from shapely import Point, STRtree

from scripts.discover_building_photos import COMMONS, RASTER, api, file_metadata
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map


RESEARCH = Path(__file__).resolve().parents[1]
CAMERA = RESEARCH / "kartaview-camera-metadata.json.gz"
SHORTLIST = RESEARCH / "wall-camera-support/source-shortlist.json"
ALIASES = {
    "anthropology and art practice building": ["Kroeber Hall"],
    "bauer wurster hall": ["Wurster Hall"],
    "berkeley art museum pacific film archive": ["BAMPFA"],
    "california memorial stadium": ["Memorial Stadium"],
    "c v starr east asian library": ["Starr East Asian Library"],
    "doe memorial library": ["Doe Library"],
    "hearst greek theatre": ["Hearst Greek Theater", "Greek Theatre"],
    "hearst memorial gymnasium": ["Hearst Gymnasium", "Hearst Gym"],
    "physics north": ["LeConte Hall"],
    "physics south": ["Old LeConte Hall"],
    "social sciences building": ["Barrows Hall"],
    "sutardja dai hall citris": ["Sutardja Dai Hall"],
    "the campanile sather tower": ["Sather Tower", "Campanile"],
}


def normalized(name):
    ascii_text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text.lower()))


def named_candidates(name):
    values = [name, re.sub(r"\s*\([^)]*\)\s*", " ", name).strip(), *ALIASES.get(normalized(name), [])]
    return list(dict.fromkeys(v for v in values if len(normalized(v)) >= 5))


def commons_search(buildings, cache):
    terms = defaultdict(set)
    for fid, row in buildings.items():
        if row["name"] and not row["candidate_files"]:
            for name in named_candidates(row["name"]):
                terms[name].add(fid)

    def search(name):
        phrase = re.sub(r'["|]', ' ', name)
        try:
            query = api(cache, COMMONS, action="query", list="search", srnamespace=6,
                        srlimit=12, srsearch=f'intitle:"{phrase}" Berkeley')
        except (OSError, RuntimeError, ValueError) as error:
            return name, (), str(error)
        exact = " " + normalized(name) + " "
        hits = [row["title"] for row in query["query"]["search"]
                if Path(row["title"]).suffix.lower() in RASTER
                and exact in " " + normalized(row["title"].removeprefix("File:")) + " "]
        return name, hits, None

    files = defaultdict(set)
    failures = {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for name, titles, error in workers.map(search, sorted(terms)):
            if error:
                failures[name] = error
            for title in titles:
                files[title].update((fid, f"Commons named filename search: {name}") for fid in terms[name])
    resolved, unresolved = file_metadata(cache, files)
    return resolved, unresolved, failures, len(terms)


def near_kartaview(buildings, features, grid):
    data = json.loads(gzip.decompress(CAMERA.read_bytes()))
    rows = [dict(zip(data["columns"], row, strict=True)) for row in data["rows"]]
    locations = [Point(*grid.project(float(p["lng"]), float(p["lat"]))) for p in rows]
    tree = STRtree(locations)
    metadata = {row["id"]: row for row in rows}
    used = set()
    for fid, footprint, _ in features:
        if fid not in buildings:
            continue
        nearby = tree.query(footprint, predicate="dwithin", distance=30)
        candidates = sorted((round(footprint.distance(locations[i]), 2), rows[i]["id"]) for i in nearby)
        used.update(ident for _, ident in candidates)
        buildings[fid]["kartaview_within_30m"] = [{"id": ident, "distance_m": distance}
                                                  for distance, ident in candidates]
    return {ident: metadata[ident] for ident in sorted(used)}


def catalogue(existing, official, cache, *, lookup):
    inputs = json.loads(existing.read_bytes())
    directory = json.loads(official.read_bytes())["paths"]
    buildings, files = inputs["buildings"], inputs["files"]
    grid = Grid(inputs["bounds_wsen"])
    features, _, source = load_map(grid, cache / "osm", building_passages=True)
    if source["responses_sha256"] != inputs["map_responses_sha256"]:
        raise ValueError("Photo discovery and build use different map snapshots")
    if sorted(fid for fid, poly, _ in features if poly.intersection(grid.polygon).area > 0.05) != sorted(buildings):
        raise ValueError("Photo catalogue must cover the complete compiled campus building set")

    discovered, unresolved, errors, terms = commons_search(buildings, cache / "commons-photo-metadata") if lookup else ({}, [], {}, 0)
    for title, row in discovered.items():
        if title not in files:
            files[title] = row
        else:
            files[title]["building_links"].extend(row["building_links"])
        for link in row["building_links"]:
            buildings[link["feature_id"]]["candidate_files"].append(title)
    stations = defaultdict(list)
    for ray in json.loads(SHORTLIST.read_bytes())["all_stations"]:
        if ray["kartaview_ids"] or ray["eligible_all_commons_ids"]:
            stations[ray["parent"]].append(dict(**ray))
    kartaview = near_kartaview(buildings, features, grid)
    parents = source["building_parent_ids"]
    for fid, row in buildings.items():
        parent = parents.get(fid, fid)
        row["parent"] = parent
        row["candidate_files"] = sorted(set(row["candidate_files"]))
        row["official_visual_leads"] = directory.get(fid, directory.get(parent, []))
        row["camera_screened_stations"] = stations[parent]
    totals = dict(features=len(buildings), distinct_parent_ids=len({b["parent"] for b in buildings.values()}),
                  features_with_commons_candidates=sum(bool(b["candidate_files"]) for b in buildings.values()),
                  unique_commons_files=len(files),
                  recognized_commons_license=sum(r["recognized_license_metadata"] for r in files.values()),
                  features_with_official_lead=sum(bool(b["official_visual_leads"]) for b in buildings.values()),
                  features_with_named_source=sum(bool(b["candidate_files"] or b["official_visual_leads"]) for b in buildings.values()),
                  features_with_nearby_camera=sum(bool(b.get("kartaview_within_30m")) for b in buildings.values()),
                  features_with_screened_camera_station=sum(bool(b["camera_screened_stations"]) for b in buildings.values()),
                  features_without_named_or_nearby_lead=sum(not (b["candidate_files"] or b["official_visual_leads"]
                                                                 or b.get("kartaview_within_30m")) for b in buildings.values()))
    return dict(bounds_wsen=grid.bounds, map_sha256=source["responses_sha256"], summary=totals,
                source_sha256={path.name: sha256(path.read_bytes()).hexdigest()
                               for path in (existing, official, CAMERA, SHORTLIST)},
                source_roles={"Commons": "Building-linked or filename-matched visual leads; verify actual facade and vintage.",
                              "official": "UC Berkeley exact campus directory image match; reference only.",
                              "KartaView": "Camera location within 30 m and prior geometric screening only; view registration and visibility unverified."},
                commons_search=dict(terms=terms, additional_files=len(discovered), unresolved_files=unresolved, errors=errors),
                buildings=buildings, commons_files=files, kartaview={"terms": "https://kartaview.org/terms", "images": kartaview})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("existing", type=Path)
    parser.add_argument("official", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--lookup", action="store_true", help="Add new filename leads through MediaWiki search")
    args = parser.parse_args()
    report = catalogue(args.existing, args.official, args.cache, lookup=args.lookup)
    write_json(args.output, report)
    print(json.dumps(report["summary"], indent=2))
