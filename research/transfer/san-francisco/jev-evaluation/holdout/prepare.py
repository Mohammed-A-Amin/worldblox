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
from shapely.geometry import shape
from shapely.ops import transform

VERSION = 'worldblox-five-district-holdout-v1'
PILOT_SALT = 'worldblox-washington-square-pilot-v1'
PILOT = 'x16_z6'
PER_GROUP = 4
SITES = {'Financial District': 'x17_z8', 'Mission and 24th': 'x15_z15', 'Outer Sunset': 'x4_z15',
         'Dogpatch': 'x19_z14', 'Alamo Square': 'x13_z11'}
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


def load_parcels(folder, receipt, regions):
    frame = STRtree(regions)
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
            if not len(frame.query(box(*poly.bounds), predicate='intersects')):
                continue
            # A nearby invalid parcel must never silently disappear from an ambiguity check.
            if not safe_poly(poly):
                row = dict(row, invalid_geometry=True)
                poly = box(*poly.bounds)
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


def main(root, pilot_input, out):
    origin = root / '.cache/san-francisco'
    district_root = root / 'build/san-francisco-detailed/districts'
    profile = root / 'worldblox/data/cities/san-francisco.json'
    compiler_dir = root / 'research/berkeley/accuracy-pilot'
    sys.path[:0] = [str(root), str(compiler_dir)]
    from city_profile import USES, load_city_profile
    known_uses = set().union(*USES.values())
    bounds, models, history = {}, {}, {}
    profile_views = json.loads(profile.read_text())['views']
    hashes = [profile, compiler_dir/'city_profile.py', root/'worldblox/grid.py']
    for name, site in [('Washington Square', PILOT), *SITES.items()]:
        district_path = district_root/site/'district.json'
        bounds[site] = json.loads(district_path.read_text())['bounds_wsen']
        hashes.append(district_path)
        if not box(*bounds[site]).contains(box(*profile_views[name]).centroid):
            raise ValueError('Anchor lies outside registered tile')
        if site == PILOT:
            continue
        evidence_path = district_root/site/'Generation evidence.json'
        hashes.append(evidence_path)
        evidence = json.loads(evidence_path.read_text())
        history[site] = {r['id']:normalize(r['use_group']) for r in evidence['city_buildings']}
        models[site] = load_city_profile(profile, bounds=bounds[site])
    regions = {site:box(*coords) for site,coords in bounds.items()}
    if any(regions[PILOT].intersects(regions[site]) for site in SITES.values()):
        raise ValueError('A selected validation district touches the original pilot district')
    pilot_digest = '312d16c5949bd3051027cd5e34112cad426dfd7194a52cba160c13cd7b5bf717'
    if digest(pilot_input) != pilot_digest:
        raise ValueError('Original pilot differs from its frozen input')
    pilot_ids = {json.loads(line)['case_id'] for line in pilot_input.read_text().splitlines()}
    archive_rec = root / 'research/transfer/san-francisco/parcel-use-receipt.json'
    receipt = json.loads(archive_rec.read_text())
    inventory = json.loads((origin/'inventory.json').read_text())
    map_path = origin/'features.sqlite'
    if digest(map_path) != inventory['index_sha256']:
        raise ValueError('Map fingerprint mismatch')
    hashes.extend([archive_rec, map_path])
    pcodes, parcels, props = load_parcels(origin/'parcel-uses', receipt, list(regions.values()))
    tree = STRtree(parcels)
    # Every planning parcel overlapping a Washington Square pilot building must intersect its register.
    # Exclude overlaps with every parcel touching that register, including unknown-use parcels.
    pilot_parcels = STRtree([parcels[i] for i in tree.query(regions[PILOT], predicate='intersects')])
    db = sqlite3.connect(f'file:{map_path}?mode=ro&immutable=1', uri=True)
    candidates, eligible = {}, []
    counts = Counter()
    for site in SITES.values():
        tile = regions[site]
        for fid, kind, tags, poly in geoms_in_bbox(db, bounds[site]):
            if not tile.covers(poly.representative_point()):
                continue
            if kind != 'building' or tags.get('building:part') not in {None,'','no'}:
                counts['parts_excluded'] += 1
                continue
            counts['whole_buildings'] += 1
            if not safe_poly(poly) or not tile.covers(poly):
                counts['invalid_or_edge'] += 1
                continue
            old_id = sha256(f'{PILOT_SALT}|{fid}'.encode()).hexdigest()
            if fid in candidates or old_id in pilot_ids:
                raise ValueError('Duplicate building in geography')
            candidates[fid] = (site, tags, poly)
    for fid, (site, tags, poly) in candidates.items():
        hits = []
        indices = tree.query(poly, predicate='intersects')
        if any(props[i].get('invalid_geometry') for i in indices):
            counts['invalid_nearby_parcel'] += 1
            continue
        for idx in indices:
            share = poly.intersection(parcels[idx]).area / poly.area
            if share > .20:
                hits.append((idx, share))
        if len(hits) != 1:
            counts['no_unique_substantial_parcel'] += 1
            continue
        idx, share = hits[0]
        parcel = parcels[idx]
        if share < .72 or parcel.area > 5 * poly.area:
            counts['coverage_or_area_filter'] += 1
            continue
        if len(pilot_parcels.query(parcel, predicate='intersects')):
            counts['overlaps_original_pilot_geography'] += 1
            continue
        neighbors = []
        for other, kind, other_tags, other_poly in geoms_in_bbox(db, parcel.bounds):
            if kind != 'building' or other_tags.get('building:part') not in {None,'','no'}:
                continue
            if not safe_poly(other_poly):
                neighbors.append(None)
                break
            if parcel.intersection(other_poly).area > .20 * other_poly.area:
                neighbors.append(other)
        if neighbors != [fid]:
            counts['multiple_buildings_or_geometry'] += 1
            continue
        label = reference(props[idx])
        if label is None:
            counts['unsupported_reference'] += 1
            continue
        eligible.append((case_id(fid), fid, idx, share, label))
    db.close()
    if len({pcodes[r[2]] for r in eligible}) != len(eligible):
        raise ValueError('One qualified parcel was associated with multiple records')
    pool = Counter(r[4] for r in eligible)
    take = {label:min(PER_GROUP, pool[label]) for label in sorted(GROUPS)}
    chosen = []
    for label in sorted(GROUPS):
        chosen.extend(sorted(row for row in eligible if row[4] == label)[:take[label]])
    for i, row in enumerate(chosen):
        if any(parcels[row[2]].intersection(parcels[other[2]]).area > 0 for other in chosen[:i]):
            raise ValueError('Selected validation parcels have overlapping area')
    # A second deterministic permutation prevents the arrival order from encoding stratum.
    chosen.sort(key=lambda r:sha256(f'{VERSION}|row-order|{r[0]}'.encode()).hexdigest())
    counts['eligible'] = len(eligible)
    counts['selected'] = len(chosen)
    by_site = Counter()
    archived = Counter()
    by_rule = Counter()
    out.mkdir(exist_ok=True, parents=True)
    with (out/'blinded-inputs.jsonl').open('w') as blind, (out/'reference-and-baseline.csv').open('w', newline='') as ref:
        writer = csv.writer(ref, lineterminator='\n')
        writer.writerow(['case_id','reference_class','baseline_class','native_style_group','archive_baseline_class',
                         'overlap_fraction','tile','eligible_in_stratum','selected_in_stratum','inclusion_probability','population_weight'])
        for token, fid, idx, share, label in chosen:
            site, tags, geo = candidates[fid]
            model = models[site]
            local = transform(model.grid.project, geo)
            clean = sanitized(tags, known_uses)
            height, source = numeric_height(tags)
            seed = int(sha256(fid.encode()).hexdigest()[:12], 16)
            group = model.classify({}, clean, height, local, seed).get('city_style_group')
            if group != model.classify({}, tags, height, local, seed).get('city_style_group'):
                raise ValueError('Sanitization changed native style choice')
            result = normalize(group)
            point = local.representative_point()
            name = next((n for n, rect, _ in model.districts if rect.covers(point)), 'default')
            footprint = affinity.translate(local, -local.centroid.x, -local.centroid.y)
            data = dict(case_id=token, tags=clean, district=name, height_m=height, height_source=source,
                        footprint_area_m2=round(local.area,2), footprint_m=json.loads(shapely.to_geojson(shapely.set_precision(footprint,0.01))))
            blind.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
            past = history[site].get(fid,'missing')
            archived['missing' if past=='missing' else ('same' if result==past else 'different')] += 1
            writer.writerow([token,label,result,group or '',past,f'{share:.6f}',site,pool[label],take[label],
                             f'{take[label]/pool[label]:.12f}',f'{pool[label]/take[label]:.12f}'])
            by_site[site] += 1
            by_rule[result] += 1
    manifest = dict(version=VERSION, named_views=SITES, tile_bounds=bounds, pilot_blind_sha256=pilot_digest,
                    source_hashes={str(p.relative_to(root)):digest(p) for p in hashes}, source_map_pbf=inventory['source_pbf'],
                    source_map_timestamp=inventory['osmium_source_timestamp'], parcel_vintage=receipt['data_as_of'],
                    parcel_source=receipt['source_page'], attrition=dict(counts), per_class_eligible=dict(sorted(pool.items())),
                    per_class_selected=take, selected_by_tile=dict(sorted(by_site.items())), baseline_counts=dict(by_rule),
                    archived_compiler_crosscheck=dict(archived), original_washington_square_parcel_envelopes_checked=len(pilot_parcels.geometries),
                    output_sha256={name:digest(out/name) for name in ['blinded-inputs.jsonl','reference-and-baseline.csv']})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:manifest[k] for k in ('attrition','per_class_eligible','per_class_selected','selected_by_tile','archived_compiler_crosscheck')},indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout',type=Path)
    parser.add_argument('pilot_blinded_inputs',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    main(args.checkout.resolve(), args.pilot_blinded_inputs.resolve(), args.output.resolve())
