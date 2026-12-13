"""Freeze a building-use pilot. Reads an existing Worldblox checkout and its source archives."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

import shapely
from shapely import affinity, box, from_wkb, STRtree
from shapely.geometry import mapping, shape
from shapely.ops import transform

VERSION = 'worldblox-washington-square-pilot-v1'
DISTRICT = 'x16_z6'
LIMIT = 32
GROUPS = {'housing', 'employment', 'retail', 'service'}
FIELDS = ('resunits', 'mips', 'pdr', 'med', 'retail', 'visitor', 'cie')
CROSSWALK = {'resunits': 'housing', 'mips': 'employment', 'med': 'employment',
             'retail': 'retail', 'pdr': 'service'}


def digest(path):
    with path.open('rb') as f:
        return sha256(f.read()).hexdigest()


def case_id(fid):
    return sha256(f'{VERSION}|{fid}'.encode()).hexdigest()


def reference(row):
    if any(row.get(k) not in {False, 'false', 'False'} for k in ('open_space', 'parking_lo', 'garage')):
        return None
    try:
        values = {k: float(row[k]) for k in FIELDS}
    except (KeyError, ValueError, TypeError):
        return None
    if not all(math.isfinite(v) and v >= 0 for v in values.values()):
        return None
    positive = [k for k, value in values.items() if value > 0]
    return CROSSWALK.get(positive[0]) if len(positive) == 1 else None


def normalize(group):
    if group == 'low_housing':
        return 'housing'
    if group in GROUPS:
        return group
    if group not in {None, 'small_untyped', 'untyped'}:
        raise ValueError(f'Unexpected compiler group {group!r}')
    return 'abstain'


def sanitized(tags, known):
    result = {}
    for key in ('building', 'building:use'):
        if value := tags.get(key):
            result[key] = value if value in known or value == 'yes' else 'other'
    for key in ('shop', 'office', 'building:material', 'start_date'):
        if tags.get(key):
            result[key] = 'present'
    return result


def geoms_in_bbox(db, bounds):
    west, south, east, north = bounds
    query = """SELECT f.id, f.kind, f.tags, f.geom FROM spatial s
               CROSS JOIN features f ON s.id = f.rowid
               WHERE s.maxx >= ? AND s.minx <= ? AND s.maxy >= ? AND s.miny <= ?
               AND f.kind IN ('building','building_part')"""
    for fid, kind, tags, blob in db.execute(query, (west, east, south, north)):
        yield fid, kind, json.loads(tags), from_wkb(blob)


def safe_poly(poly):
    if poly.geom_type not in {'Polygon','MultiPolygon'} or not poly.is_valid or poly.area <= 0:
        return False
    return True


def load_parcels(folder, receipt, bounds):
    rect = box(*bounds)
    seen = set()
    ids, polygons, props = [], [], []
    for name, expected in sorted(receipt['source_file_sha256'].items()):
        page = folder / name
        raw = page.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f'Parcel source mismatch: {name}')
        for feature in json.loads(raw)['features']:
            row = feature['properties']
            pid = row['ludb_id']
            if pid in seen:
                raise ValueError('Repeated source parcel ID')
            seen.add(pid)
            if not feature['geometry']:
                continue
            poly = shape(feature['geometry'])
            if not rect.intersects(box(*poly.bounds)):
                continue
            # A nearby invalid parcel must never silently disappear from an ambiguity check.
            if not safe_poly(poly):
                raise ValueError('Invalid parcel geometry near cohort; manual handling required.')
            ids.append(pid)
            polygons.append(poly)
            props.append(row)
    if len(seen) != receipt['parcel_rows']:
        raise ValueError('Source parcel inventory is incomplete')
    return ids, polygons, props


def numeric_height(tags):
    # OSM-map-only pilot. No municipal height, labels, or other parcel fields.
    for key, scale in [('height', 1), ('building:height', 1), ('building:levels', 3)]:
        raw = str(tags.get(key, ''))
        if match := re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(?:m)?\s*', raw):
            h = float(match.group(1)) * scale
            if h > 0:
                return h, key
    return 8., 'fixed_default'


def main(root, out):
    origin = root / '.cache/san-francisco'
    district = root / 'build/san-francisco-detailed/districts' / DISTRICT
    profile = root / 'worldblox/data/cities/san-francisco.json'
    compiler_dir = root / 'research/berkeley/accuracy-pilot'
    sys.path[:0] = [str(root), str(compiler_dir)]
    from city_profile import USES, load_city_profile
    known_uses = set().union(*USES.values())
    boundary = json.loads((district / 'district.json').read_text())['bounds_wsen']
    tile = box(*boundary)
    model = load_city_profile(profile, bounds=boundary)
    evidence = json.loads((district / 'Generation evidence.json').read_text())
    historic = {row['id']: normalize(row['use_group']) for row in evidence['city_buildings']}
    archive_rec = root / 'research/transfer/san-francisco/parcel-use-receipt.json'
    receipt = json.loads(archive_rec.read_text())
    inventory = json.loads((origin/'inventory.json').read_text())
    map_path = origin / 'features.sqlite'
    if digest(map_path) != inventory['index_sha256']:
        raise ValueError('Map fingerprint mismatch')

    counts = Counter()
    records = {}
    db = sqlite3.connect(f'file:{map_path}?mode=ro&immutable=1', uri=True)
    for fid, kind, tags, poly in geoms_in_bbox(db, boundary):
        if not tile.covers(poly.representative_point()):
            continue
        if kind != 'building' or tags.get('building:part') not in {None, '', 'no'}:
            counts['parts_excluded'] += 1
            continue
        counts['whole_buildings_in_tile'] += 1
        if not safe_poly(poly) or not tile.covers(poly):
            counts['invalid_or_boundary_crossing'] += 1
            continue
        if fid in records:
            raise ValueError('Duplicate primary feature ID')
        records[fid] = (tags, poly)

    pids, parcels, props = load_parcels(origin/'parcel-uses', receipt, boundary)
    tree = STRtree(parcels)
    eligible = []
    for fid, (tags, poly) in records.items():
        candidates = []
        for idx in tree.query(poly, predicate='intersects'):
            coverage = poly.intersection(parcels[idx]).area / poly.area
            if coverage > .20:
                candidates.append((idx, coverage))
        if len(candidates) != 1:
            counts['no_unique_substantial_parcel'] += 1
            continue
        idx, coverage = candidates[0]
        parcel = parcels[idx]
        if coverage < .72 or parcel.area > 5 * poly.area:
            counts['coverage_or_area_filter'] += 1
            continue
        # Count the full city, including outsiders, unlabelled parcels, and duplicate whole geometries.
        matches = []
        invalid_neighbor = False
        for other, kind, other_tags, other_poly in geoms_in_bbox(db, parcel.bounds):
            if kind != 'building' or other_tags.get('building:part') not in {None, '', 'no'}:
                continue
            if not safe_poly(other_poly):
                invalid_neighbor = True
                break
            if parcel.intersection(other_poly).area > .20 * other_poly.area:
                matches.append(other)
        if invalid_neighbor or matches != [fid]:
            counts['multiple_whole_buildings_or_invalid_neighbor'] += 1
            continue
        label = reference(props[idx])
        if label is None:
            counts['unsupported_mixed_unknown_or_flagged_reference'] += 1
            continue
        eligible.append((case_id(fid), fid, idx, coverage, label))
    db.close()
    counts['eligible_before_hash_cap'] = len(eligible)
    selected = sorted(eligible)[:LIMIT]
    counts['hash_cap_excluded'] = len(eligible) - len(selected)
    counts['frozen_cases'] = len(selected)
    if len({pids[row[2]] for row in eligible}) != len(eligible):
        raise ValueError('Same parcel appears twice in eligible set')

    by_ref = Counter()
    by_base = Counter()
    archive_compare = Counter()
    by_tags = Counter()
    out.mkdir(parents=True, exist_ok=True)
    with (out/'blinded-inputs.jsonl').open('w') as blind, (out/'reference-and-baseline.csv').open('w', newline='') as ref:
        writer = csv.writer(ref, lineterminator='\n')
        writer.writerow(['case_id','reference_class','baseline_class','native_style_group','archive_baseline_class','overlap_fraction'])
        for token, fid, idx, coverage, label in selected:
            tags, geo = records[fid]
            local = transform(model.grid.project, geo)
            clean = sanitized(tags, known_uses)
            height, source = numeric_height(tags)
            seed = int(sha256(fid.encode()).hexdigest()[:12], 16)
            group = model.classify({}, clean, height, local, seed).get('city_style_group')
            expected_group = model.classify({}, tags, height, local, seed).get('city_style_group')
            if group != expected_group:
                raise ValueError('Sanitization altered native decision')
            choice = normalize(group)
            point = local.representative_point()
            name = next((n for n, rect, _ in model.districts if rect.covers(point)), 'default')
            footprint = affinity.translate(local, -local.centroid.x, -local.centroid.y)
            active = (tags.get('building:use') or tags.get('building')) in known_uses or bool(tags.get('shop') or tags.get('office'))
            by_tags['with_explicit_use_signal' if active else 'without_explicit_use_signal'] += 1
            data = dict(case_id=token, tags=clean, district=name, height_m=height, height_source=source,
                        footprint_area_m2=round(local.area,2),
                        footprint_m=json.loads(shapely.to_geojson(shapely.set_precision(footprint, 0.01))))
            blind.write(json.dumps(data, separators=(',',':'), allow_nan=False)+'\n')
            past = historic.get(fid, 'missing')
            archive_compare['missing' if past=='missing' else ('same' if choice==past else 'different')] += 1
            writer.writerow([token, label, choice, group or '', past, f'{coverage:.6f}'])
            by_ref[label] += 1
            by_base[choice] += 1
    manifest = dict(version=VERSION, tile=DISTRICT, bounds_wsen=boundary, limit=LIMIT,
                    source_hashes={str(p.relative_to(root)):digest(p) for p in
                                   (map_path, archive_rec, profile, compiler_dir/'city_profile.py', root/'worldblox/grid.py',
                                    district/'district.json', district/'Generation evidence.json')},
                    source_map_pbf=inventory['source_pbf'], source_map_timestamp=inventory['osmium_source_timestamp'],
                    parcel_vintage=receipt['data_as_of'], parcel_source=receipt['source_page'],
                    attrition=dict(counts), reference_counts=dict(by_ref), baseline_counts=dict(by_base),
                    archived_compiler_crosscheck=dict(archive_compare), map_tags=dict(by_tags),
                    output_sha256={x:digest(out/x) for x in ('blinded-inputs.jsonl','reference-and-baseline.csv')})
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    print(json.dumps({k:manifest[k] for k in ['attrition','reference_counts','baseline_counts','map_tags','archived_compiler_crosscheck']},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    main(args.checkout.resolve(), args.output.resolve())
