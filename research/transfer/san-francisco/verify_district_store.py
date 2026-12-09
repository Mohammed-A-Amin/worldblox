"""Verify the detailed city district index against its selection, land and original native place contents."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sqlite3
from xml.parsers import expat

import numpy as np
from pyproj import Transformer
import shapely
from shapely.geometry import box, shape

from district_store import digest


NODE = re.compile(r"^r\d+_c\d+_([wr]\d+[\d._]*)_\d+_\d+_\d+_[a-zA-Z]")
CHUNK = 1 << 20


def parse_place(archive):
    """Stream the XML once, retaining only its native mesh manifest and one facade batch."""
    items=[]
    manifest=None
    modules=0
    capture=None
    content=[]
    parser=expat.ParserCreate()
    def start(tag, attrs):
        nonlocal capture,content
        if tag=="Item":
            items.append([attrs["class"],None])
        elif tag=="string" and items:
            prop=attrs.get("name")
            if prop=="Name" or (prop=="Value" and items[-1][0]=="StringValue" and
                    ((len(items)>=2 and items[-2][1]=="FacadeBatches") or
                    items[-1][1] in {"manifest","LocalFacadePlacements"})):
                capture=prop
                content=[]
    def chars(value):
        if capture:
            content.append(value)
    def end(tag):
        nonlocal capture,manifest,content,modules
        if tag=="Item":
            items.pop()
        elif tag=="string" and capture:
            text="".join(content)
            if capture=="Name":
                items[-1][1]=text
            elif items[-1][1]=="manifest":
                if manifest is not None:
                    raise ValueError("Duplicate native manifest")
                manifest=json.loads(text)
            elif items[-1][1]=="LocalFacadePlacements":
                modules+=len(json.loads(text)["modules"])
            else:
                modules+=len(json.loads(text))
            capture=None
            content=[]
    parser.StartElementHandler=start
    parser.CharacterDataHandler=chars
    parser.EndElementHandler=end
    digest_state=sha256()
    with subprocess.Popen(["zstd","-dcq","--",archive],stdout=subprocess.PIPE) as proc:
        while data:=proc.stdout.read(CHUNK):
            digest_state.update(data)
            parser.Parse(data,False)
        if proc.wait():
            raise ValueError(f"Zstandard decoding failed for {archive}")
    parser.Parse(b"",True)
    if not manifest or not manifest["meshes"]:
        raise ValueError("Native mesh manifest is missing or empty")
    ids=set()
    kit_nodes=set()
    for mesh in manifest["meshes"]:
        if mesh.get("collisionProxy"):
            continue
        match=NODE.match(mesh["node"])
        if match:
            ids.add(match[1])
        if mesh["node"].startswith("Kit-"):
            kit_nodes.add(mesh["node"][4:])
    return digest_state.hexdigest(),ids,modules,len(kit_nodes)


def unique_rows(rows):
    data={r["id"]:r for r in rows}
    if len(data)!=len(rows):
        raise ValueError("Duplicate district ID")
    return data


def verify_one(index_dir, selection, record, *, compiler_receipts=False, frozen_source=None):
    district=record["id"]
    archive=(index_dir/record["archive"]).resolve()
    if not archive.is_relative_to(index_dir):raise ValueError("Archive outside the city index")
    if archive.stat().st_size!=record["archived_bytes"] or digest(archive)!=record["archived_sha256"]:
        raise ValueError("Compressed bytes differ from the district receipt")
    sidecar=archive.with_suffix(archive.suffix+".sources.json")
    evidence=json.loads(sidecar.read_bytes())
    if not np.allclose(record["bounds_wsen"],selection["bounds_wsen"],rtol=0,atol=1e-9):
        raise ValueError("Packaged district bounds differ from selection")
    if not np.allclose(evidence["bounds_wsen"],selection["bounds_wsen"],rtol=0,atol=1e-9):
        raise ValueError("District manifest bounds differ from selection")
    xml_sha,ids,modules,nkits=parse_place(archive)
    if record["place_sha256"]!=xml_sha or evidence["place_sha256"]!=xml_sha:
        raise ValueError("Original place checksum differs")
    if modules!=evidence["facade_modules"] or modules!=record["facade_modules"] or (modules and not nkits):
        raise ValueError("Original kit placement count or kit templates disagree")
    parents={}
    if compiler_receipts:
        directory=archive.parent
        actual=json.loads((directory/"Generation evidence.json").read_bytes())
        src=directory/"sources.json"
        native=actual.get("studio_places",[])
        listed=json.loads((directory/"building-ids.json").read_bytes())
        if len(listed) != len(evidence["features"]) or set(listed) != set(evidence["features"]):
            raise ValueError("Building-ID list differs from the stock compiler manifest")
        if (actual["geometry_path"] != "compiler to native MeshParts" or len(native) != 1
                or native[0]["sha256"] != xml_sha or actual["unsupported_facade_modules"] != 0
                or actual["tile_checks"]["unique_building_features"] != len(listed)
                or actual["tile_checks"]["tiles"] != record["tiles"] or actual["facade_modules"] != modules):
            raise ValueError("Detailed generator receipt differs from decoded place")
        if digest(src)!=actual["source_manifest_sha256"]:
            raise ValueError("District source snapshot manifest differs from stock receipt")
        snapshot=json.loads(src.read_bytes())
        if not np.allclose(snapshot["survey"]["bounds"],selection["bounds_wsen"],rtol=0,atol=1e-9):
            raise ValueError("Source survey and native district use different bounds")
        if frozen_source is not None:
            source=record["source"]
            for key in ("map_sha256","terrain_sha256","osm_pbf_sha256","osm_timestamp"):
                if source[key]!=frozen_source[key]:
                    raise ValueError(f"Packaged source differs from frozen snapshot: {key}")
            if source["map_sha256"] not in snapshot["map"]["responses_sha256"].values():
                raise ValueError("Compiler source file differs from the frozen map response")
            if source["terrain_sha256"]!=snapshot["survey"]["snapshot_sha256"]:
                raise ValueError("Compiler source file differs from the frozen survey")
        part_map=snapshot["map"]["building_parent_ids"]
        parents={fid:part_map[fid] for fid in listed if fid in part_map}
    expected={fid.replace(":","_"):fid for fid in evidence["features"]}
    return {"id":district,"components":evidence["features"],"parents":parents,"modules":modules,"kits":nkits,
            "absent_nodes":sorted(expected[k] for k in expected.keys()-ids),
            "unexpected_nodes":sorted(ids-expected.keys())}


def land_coverage(land_path, districts):
    raw=json.loads(land_path.read_bytes())
    city=shape(raw["geometry"])
    boxes=[box(*r["bounds_wsen"]) for r in districts]
    coverage=shapely.union_all(boxes) if boxes else shapely.GeometryCollection()
    # Intersect the exact WGS84 rectangles first, then report areas in the same
    # UTM zone as the independent San Francisco Census inventory (city_sources.py).
    metric=Transformer.from_crs(4326,32610,always_xy=True)
    def area(polygon):
        return shapely.transform(polygon,metric.transform,interleaved=False).area
    areas=sorted(shapely.get_parts(city),key=area,reverse=True)
    return [{"component_by_descending_area":n,"area_m2":round(area(p),2),
             "uncovered_m2":round(area(p.difference(coverage)),3)} for n,p in enumerate(areas)]


def run(index_path, selection_path, land_path, workers=3):
    index=json.loads(index_path.read_bytes())
    plan=json.loads(selection_path.read_bytes())
    records=unique_rows(index["districts"])
    planned=unique_rows(plan["districts"])
    root=index_path.resolve().parent
    snapshot_file=root/"source-snapshots.json"
    frozen=json.loads(snapshot_file.read_bytes())["districts"] if snapshot_file.exists() else None
    if index["frame_bounds_wsen"]!=plan["frame_bounds_wsen"]:
        raise ValueError("Index frame differs from frozen selection")
    missing=sorted(planned.keys()-records.keys())
    extra=sorted(records.keys()-planned.keys())
    issues={}
    def check(key):
        try:
            return key,verify_one(root,planned[key],records[key],compiler_receipts=True,
                                  frozen_source=frozen[key] if frozen is not None else None)
        except (OSError,ValueError,KeyError,expat.ExpatError) as error:
            return key,str(error)
    occurrences=defaultdict(list)
    absent={};unexpected={}
    modules=0
    parents=set()
    valid=[]
    with ThreadPoolExecutor(workers) as pool:
        for key,result in pool.map(check,sorted(records.keys() & planned.keys())):
            if isinstance(result,str):
                issues[key]=result
                continue
            valid.append(key)
            parents.update(result["parents"].values())
            if result["absent_nodes"]:absent[key]=result["absent_nodes"]
            if result["unexpected_nodes"]:unexpected[key]=result["unexpected_nodes"]
            for fid,clipped in result["components"].items():
                occurrences[fid].append((key,clipped))
            modules+=result["modules"]
    duplicates={k:v for k,v in occurrences.items() if len(v)>1}
    # A relation can have multiple disconnected components. These aren't duplicate geometry simply
    # because its OSM feature ID recurs. Preserve that ambiguity in the diagnostic.
    nonclipped={fid:[district for district,flag in rows if not flag] for fid,rows in duplicates.items()
                if sum(not flag for district,flag in rows)>1}
    coverage=land_coverage(land_path,[planned[k] for k in valid])
    covered=all(r["uncovered_m2"]<=max(.02,r["area_m2"]*1e-8) for r in coverage)
    source_report={}
    index_db=land_path.parent/"features.sqlite"
    if index_db.exists():
        with sqlite3.connect(f"file:{index_db}?mode=ro",uri=True) as db:
            county={x[0] for x in db.execute("SELECT id FROM features WHERE kind IN ('building','building_part')")}
        normalized=lambda vals: {re.match(r"^[wr]\d+",v)[0] for v in vals if re.match(r"^[wr]\d+",v)}
        direct=normalized(occurrences)
        via_parts=normalized(parents)
        rem=sorted(county-direct-via_parts)
        source_report={"raw_county_building_and_part_ids":len(county),"direct_native_osm_ids":len(direct & county),
                       "additional_osm_parent_ids_represented_by_parts":len((via_parts-direct)&county),
                       "county_osm_ids_without_matched_representation":len(rem),"unmatched_examples":rem[:20],
                       "out_of_county_or_source_difference_ids":len(direct-county),
                       "scope":"Raw county index vs stock compiler feature IDs after shell/part resolution and clipping. This inventory is supplemental to the exact per-district manifest-to-native check."}
        if not missing and not issues:
            from worldblox.mapdata import _outdoor

            outdoor=[]
            with sqlite3.connect(f"file:{index_db}?mode=ro",uri=True) as db:
                for i in range(0,len(rem),500):
                    batch=rem[i:i+500]
                    placeholders=",".join("?" for _ in batch)
                    rows=db.execute(f"SELECT id,tags FROM features WHERE kind IN ('building','building_part') AND id IN ({placeholders})",batch)
                    outdoor.extend(fid for fid,tags in rows if _outdoor(json.loads(tags)))
            source_report.update(unmatched_ids_excluded_by_stock_outdoor_filter=len(rem)-len(outdoor),
                                 other_unmatched_raw_osm_ids=sorted(outdoor))
    return {"complete":not (missing or extra or issues or absent or unexpected) and covered,
            "expected_districts":len(planned),"indexed_districts":len(records),"verified_districts":len(valid),
            "missing_districts":missing,"unexpected_districts":extra,"invalid_districts":issues,
            "district_sources_matched_to_frozen_inputs":len(valid) if frozen is not None else None,
            "facade_placements_verified":modules,
            "district_feature_occurrences":sum(len(v) for v in occurrences.values()),
            "unique_compiler_component_ids":len(occurrences),
            "feature_ids_repeated_across_districts":len(duplicates),
            "repeat_occurrences_beyond_first":sum(len(v)-1 for v in duplicates.values()),
            "repeated_ids_with_multiple_unclipped_records":nonclipped,
            "manifest_components_without_identified_native_node":absent,
            "native_component_nodes_absent_from_manifest":unexpected,
            "raw_osm_inventory_comparison":source_report,"land_components":coverage,"land_area_crs":"EPSG:32610",
            "all_land_covered":covered}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("index",type=Path)
    ap.add_argument("selection",type=Path)
    ap.add_argument("land",type=Path)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    report=run(args.index,args.selection,args.land,args.workers)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(f"{report['verified_districts']}/{report['expected_districts']} districts verified; "
          f"{report['unique_compiler_component_ids']} unique source components; "
          f"complete={report['complete']}")
    return 0 if report["complete"] else 1


if __name__=="__main__":raise SystemExit(main())
