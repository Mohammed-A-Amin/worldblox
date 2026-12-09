"""Prepare San Francisco land and indexed OSM features for an offline WGS84 city build.

Install fiona, shapely, pyproj and osmium (Python). The optional --osmium binary
restricts the much larger northern California OSM extract before area assembly.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
from urllib.request import urlopen
import shutil
import tempfile

import fiona
import osmium
from pyproj import Transformer
import shapely
from shapely.geometry import shape, mapping, Polygon, MultiPolygon

FACES = "https://www2.census.gov/geo/tiger/TIGER2026/FACES/tl_2026_06075_faces.zip"
PBF = "https://download.geofabrik.de/north-america/us/california/norcal/norcal-261206.osm.pbf"
KEYS = ("building", "building:part", "highway", "natural", "landuse", "leisure", "amenity",
        "water", "waterway", "railway", "man_made", "barrier", "entrance", "historic",
        "tourism", "public_transport", "place", "area:highway", "bridge")


def snapshot(url, target):
    if target.is_file():
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            with urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, out)
            out.close()
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


def fingerprint(path):
    with path.open("rb") as src:
        digest = sha256()
        while chunk := src.read(1024 * 1024):
            digest.update(chunk)
        return digest.hexdigest()


def borders(directory):
    path = directory / FACES.split("/")[-1]
    snapshot(FACES, path)
    faces, flags = [], []
    with fiona.open(f"zip://{path.resolve()}") as dataset:
        to_wgs = Transformer.from_crs(dataset.crs, 4326, always_xy=True).transform
        for record in dataset:
            facets = record.properties
            if facets["COUNTYFP"] == "075" and facets["STATEFP"] == "06":
                flags.append(facets["LWFLAG"])
                faces.append(shape(record.geometry))
    land = shapely.transform(shapely.union_all([g for g, flag in zip(faces, flags) if flag == "L"]), to_wgs, interleaved=False)
    county = shapely.transform(shapely.union_all(faces), to_wgs, interleaved=False)
    parts = sorted(shapely.get_parts(land), key=lambda g: -g.area)
    land = MultiPolygon(parts)
    metric = Transformer.from_crs(4326, 26910, always_xy=True).transform
    properties = {"source": FACES, "source_sha256": fingerprint(path), "county_fips": "06075",
                  "selection": "LWFLAG = L", "faces_by_water_flag": dict(Counter(flags)),
                  "land_area_km2_utm10n": shapely.transform(land, metric, interleaved=False).area / 1e6,
                  "components": len(parts), "bounds": land.bounds}
    feature = {"type": "Feature", "properties": properties, "geometry": mapping(land)}
    (directory / "land.geojson").write_text(json.dumps(feature, separators=(",", ":")) + "\n")
    return land, county, properties


def kind_for_area(tags):
    if tags.get("building:part", "no") != "no":
        return "building_part"
    if tags.get("building", "no") != "no":
        return "building"
    if (tags.get("area:highway") or tags.get("landuse") or tags.get("leisure") or
            tags.get("natural") in {"wood", "scrub", "heath", "beach", "wetland", "water", "grassland", "bare_rock"} or
            tags.get("water") or tags.get("waterway") in {"riverbank", "dock"} or
            tags.get("place") == "square" or tags.get("amenity") in {"parking", "grave_yard"} or
            tags.get("man_made") in {"pier", "bridge"} or (tags.get("area") == "yes" and tags.get("highway"))):
        return "area"
    return None


def kind_for_way(tags):
    if tags.get("area") == "yes" or tags.get("area:highway"):
        return None
    if tags.get("highway"):
        return "road"
    if tags.get("railway") in {"rail", "tram", "light_rail", "subway", "narrow_gauge", "funicular"}:
        return "rail"
    if tags.get("waterway") in {"river", "stream", "canal", "ditch", "drain"}:
        return "waterway"
    if tags.get("barrier") in {"wall", "retaining_wall", "fence", "hedge", "guard_rail"} or tags.get("man_made") == "pier":
        return "structure"
    return None


def kind_for_node(tags):
    if tags.get("entrance", "no") != "no":
        return "entrance"
    if tags.get("natural") == "tree":
        return "tree"
    if (tags.get("amenity") in {"bench", "waste_basket", "bicycle_parking", "drinking_water", "fountain"} or
            tags.get("highway") in {"crossing", "street_lamp", "bus_stop", "traffic_signals"} or
            tags.get("barrier") == "bollard" or tags.get("historic") in {"monument", "memorial"} or
            tags.get("tourism") == "artwork"):
        return "prop"
    return None


def prepare_index(pbf, target, land, county, osmium_binary=None):
    with osmium.io.Reader(str(pbf)) as source:
        timestamp = source.header().get("osmosis_replication_timestamp")
    if osmium_binary:
        clipped = target.parent / (pbf.stem + "-06075.osm.pbf")
        if not clipped.exists():
            # Some bridge/park member ways begin outside the boundary. Keep complete ways.
            w, s, e, n = county.bounds
            bbox = ",".join(str(x) for x in (w - .005, s - .005, e + .005, n + .005))
            with tempfile.TemporaryDirectory(dir=target.parent) as crop_dir:
                tmp = Path(crop_dir) / clipped.name
                subprocess.run([osmium_binary, "extract", "-s", "smart", "-S", "types=multipolygon",
                                "-b", bbox, "-o", str(tmp), str(pbf)], check=True)
                tmp.replace(clipped)
        pbf = clipped
    processor = (osmium.FileProcessor(str(pbf)).with_areas()
                 .with_filter(osmium.filter.KeyFilter(*KEYS)))
    factory = osmium.geom.WKBFactory()
    dry_region = shapely.union_all([Polygon(g.exterior) for g in land.geoms])
    shapely.prepare(dry_region)
    shapely.prepare(county)
    counts = Counter()
    invalid = Counter()
    # Write to a fresh file so failed replays cannot replace a working index.
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        tmp = Path(staging) / "features.sqlite"
        db = sqlite3.connect(tmp)
        with db:
            db.executescript("""
                CREATE TABLE features (id TEXT, kind TEXT, tags TEXT, geom BLOB);
                CREATE VIRTUAL TABLE spatial USING rtree(id, minx, maxx, miny, maxy);
            """)
            for obj in processor:
                tags = obj.tags
                if obj.is_area():
                    kind = kind_for_area(tags)
                    if not kind:
                        continue
                    fid = ("w" if obj.from_way() else "r") + str(obj.orig_id())
                    create_geometry = factory.create_multipolygon
                elif obj.is_way():
                    kind = kind_for_way(tags)
                    if not kind or (obj.is_closed() and kind_for_area(tags) == "area" and not tags.get("highway")):
                        continue
                    fid = "w" + str(obj.id)
                    create_geometry = factory.create_linestring
                elif obj.is_node():
                    kind = kind_for_node(tags)
                    if not kind:
                        continue
                    fid = "n" + str(obj.id)
                    create_geometry = factory.create_point
                else:
                    continue
                try:
                    g = shapely.from_wkb(create_geometry(obj))
                except (RuntimeError, osmium.InvalidLocationError):
                    invalid[kind] += 1
                    continue
                if not county.intersects(g):
                    continue
                # Preserve mapped transport across the water, piers and buildings on piers.
                water_structure = (kind in {"road", "rail", "building", "building_part"} or
                                   tags.get("man_made") in {"bridge", "pier"})
                if not water_structure and not dry_region.intersects(g):
                    continue
                if not g.is_valid:
                    g = shapely.make_valid(g)
                if not county.covers(g):
                    g = g.intersection(county)
                    if g.is_empty:
                        continue
                minx, miny, maxx, maxy = g.bounds
                row = db.execute("INSERT INTO features VALUES (?,?,?,?)",
                                 (fid, kind, json.dumps(dict(tags), sort_keys=True, separators=(",", ":")), g.wkb))
                db.execute("INSERT INTO spatial VALUES (?,?,?,?,?)", (row.lastrowid, minx, maxx, miny, maxy))
                counts[kind] += 1
            db.executescript("CREATE INDEX ix_features_kind ON features(kind); CREATE UNIQUE INDEX ix_features_id_kind ON features(id,kind);")
        db.close()
        tmp.replace(target)
    return {"features_by_kind": dict(counts), "unreadable_geometries_in_source_extract_by_kind": dict(invalid),
            "osmium_source_timestamp": timestamp}



def audit_index(path, land):
    """Confirm index integrity and find which separated land pieces have mapped objects."""
    per_component = []
    db = sqlite3.connect(path)
    try:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Spatial database integrity check failed")
        feature_rows, indexed_rows = db.execute(
            "SELECT (SELECT count(*) FROM features), (SELECT count(*) FROM spatial)"
        ).fetchone()
        if feature_rows != indexed_rows:
            raise ValueError("Missing entries in feature spatial index")
        bbox_query = """SELECT f.kind, f.geom FROM spatial s JOIN features f ON f.rowid=s.id
                        WHERE s.maxx>=? AND s.minx<=? AND s.maxy>=? AND s.miny<=?"""
        for i, component in enumerate(land.geoms):
            minx, miny, maxx, maxy = component.bounds
            result = db.execute(bbox_query, (minx, maxx, miny, maxy))
            counts = Counter()
            shapely.prepare(component)
            while rows := result.fetchmany(1024):
                kinds, wkbs = zip(*rows)
                hits = shapely.intersects(component, shapely.from_wkb(wkbs))
                counts.update(kind for kind, hit in zip(kinds, hits) if hit)
            per_component.append({"component": i, "bounds": component.bounds,
                                  "intersecting_features_by_kind": dict(counts)})
    finally:
        db.close()
    return per_component


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--boundary-only", action="store_true")
    p.add_argument("--osmium", help="Path to osmium-tool for a faster initial regional crop")
    args = p.parse_args()
    folder = args.directory
    folder.mkdir(parents=True, exist_ok=True)
    land, county, summary = borders(folder)
    print("Boundary ready", json.dumps(summary), flush=True)
    if args.boundary_only:
        return
    source = folder / PBF.split("/")[-1]
    snapshot(PBF, source)
    index = folder / "features.sqlite"
    records = prepare_index(source, index, land, county, args.osmium)
    result = {"land": summary, "source_pbf": PBF, "source_pbf_sha256": fingerprint(source),
              "index_sha256": fingerprint(index), "land_component_checks": audit_index(index, land),
              "osm_credit": "© OpenStreetMap contributors, ODbL 1.0", **records}
    (folder / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(records), flush=True)


if __name__ == "__main__":
    main()
