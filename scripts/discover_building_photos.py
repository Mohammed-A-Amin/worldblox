"""Inventory candidate photo metadata by exact building identity in a Worldblox build."""

import argparse
import json
import re
import tempfile
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from html import unescape
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from worldblox.export import write_json
from worldblox.street_review import verified_file

DATA = "https://www.wikidata.org/w/api.php"
COMMONS = "https://commons.wikimedia.org/w/api.php"
AGENT = "Worldblox/0.1 (UC Berkeley CS180 educational media inventory; https://github.com/Mohammed-A-Amin/worldblox)"
RASTER = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".avif"}
MEDIA_TYPES = {"image/jpeg", "image/png", "image/webp", "image/tiff", "image/avif"}


def api(cache, base, **params):
    url = (
        base
        + "?"
        + urlencode({"format": "json", "formatversion": "2", "maxlag": 5, **params})
    )
    path = cache / (sha256(url.encode()).hexdigest() + ".json")
    if path.is_file():
        return json.loads(path.read_bytes())
    cache.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        delay = 2 ** (attempt + 1)
        try:
            with urlopen(
                Request(url, headers={"User-Agent": AGENT}), timeout=20
            ) as response:
                raw = response.read()
            body = json.loads(raw)
            if "error" in body and body["error"]["code"] != "maxlag":
                raise ValueError(f"{base}: {body['error']}")
            if "error" not in body:
                with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                    tmp.write(raw)
                Path(tmp.name).replace(path)
                time.sleep(0.15)
                return body
        except HTTPError as exc:
            if exc.code not in (429, 502, 503, 504):
                raise
            retry = exc.headers.get("Retry-After", "")
            if retry.isdigit():
                if int(retry) > 30:
                    raise
                delay = max(delay, int(retry))
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(delay)
    raise RuntimeError(
        f"{base} did not serve a successful response after three attempts"
    )


def batches(values, size):
    ordered = sorted(values)
    for start in range(0, len(ordered), size):
        yield ordered[start : start + size]


def buildings(build, cache):
    manifest = json.loads((build / "manifest.json").read_bytes())
    pinned = json.loads((build / "sources.json").read_bytes())["map"][
        "responses_sha256"
    ]
    osm = {}
    for url in sorted(pinned, key=lambda u: ("/map.json?" not in u, u)):
        path = cache / "osm" / (sha256(url.encode()).hexdigest()[:24] + ".json")
        for obj in json.loads(verified_file(path, pinned[url]))["elements"]:
            if obj["type"] in ("way", "relation"):
                osm.setdefault(obj["type"][0] + str(obj["id"]), obj.get("tags", {}))
    inventory = {}
    for feature in manifest["features"]:
        fid = feature["id"]
        base = re.fullmatch(r"([wr]\d+)(?:[:.]\d+)*", fid)
        if not base or base[1] not in osm:
            raise ValueError(f"Missing OSM object for {fid}")
        tags = osm[base[1]]
        inventory[fid] = {
            "name": feature.get("name"),
            "tile": feature["owner"],
            "osm_object": base[1],
            "wikidata": tags.get("wikidata"),
            "wikimedia_commons": tags.get("wikimedia_commons"),
        }
    return manifest, pinned, inventory


def resolve_targets(cache, inventory):
    qids = {
        e["wikidata"]
        for e in inventory.values()
        if re.fullmatch(r"Q\d+", e["wikidata"] or "")
    }
    entities = {}
    for batch in batches(qids, 25):
        result = api(
            cache,
            DATA,
            action="wbgetentities",
            ids="|".join(batch),
            props="claims|sitelinks",
            sitefilter="commonswiki",
        )
        entities.update(result.get("entities", {}))
    collections, files = defaultdict(set), defaultdict(set)

    def add(value, fid, reason):
        if value and (value.startswith("Category:") or ":" not in value):
            collections[value.replace("_", " ")].add((fid, reason))
        elif value.startswith("File:") and Path(value).suffix.lower() in RASTER:
            files[value.replace("_", " ")].add((fid, reason))

    for fid, record in inventory.items():
        add(record["wikimedia_commons"] or "", fid, "OSM wikimedia_commons")
        qid = record["wikidata"]
        item = entities.get(qid, {})
        data = item.get("claims", {})
        for prop, prefix in (("P373", "Category:"), ("P18", "File:")):
            for claim in data.get(prop, []):
                value = claim["mainsnak"].get("datavalue", {}).get("value")
                if claim.get("rank") != "deprecated" and isinstance(value, str):
                    add(prefix + value, fid, f"{qid} {prop}")
        add(
            item.get("sitelinks", {}).get("commonswiki", {}).get("title", ""),
            fid,
            f"{qid} Commons sitelink",
        )
    return collections, files


def direct_members(cache, collections, files, limit):
    status = {}
    for title, refs in sorted(collections.items()):
        count = 0
        continuation = {}
        while count < limit:
            size = min(250, limit - count)
            if title.startswith("Category:"):
                body = api(
                    cache,
                    COMMONS,
                    action="query",
                    list="categorymembers",
                    cmtitle=title,
                    cmtype="file",
                    cmlimit=size,
                    **continuation,
                )
                members = body["query"]["categorymembers"]
            else:
                body = api(
                    cache,
                    COMMONS,
                    action="query",
                    titles=title,
                    prop="images",
                    imlimit=size,
                    **continuation,
                )
                members = body["query"]["pages"][0].get("images", [])
            for member in members:
                if Path(member["title"]).suffix.lower() in RASTER:
                    files[member["title"]].update(
                        (fid, f"{reason} → {title}") for fid, reason in refs
                    )
            count += len(members)
            continuation = body.get("continue", {})
            if not continuation:
                break
        status[title] = {
            "direct_files_listed": count,
            "more_direct_files": bool(continuation),
        }
    return status


def text(value):
    return unescape(re.sub(r"<[^>]*>", "", value)).strip()


def file_metadata(cache, files):
    records = {}
    unresolved = []
    fields = "DateTimeOriginal|LicenseShortName|LicenseUrl|Artist|Credit|AttributionRequired|UsageTerms"
    for batch in batches(files, 25):
        data = api(
            cache,
            COMMONS,
            action="query",
            prop="imageinfo",
            titles="|".join(batch),
            redirects=1,
            iiprop="timestamp|url|size|mime|sha1|extmetadata",
            iiextmetadatafilter=fields,
        )["query"]
        aliases = {
            e["from"]: e["to"]
            for e in data.get("normalized", []) + data.get("redirects", [])
        }
        pages = {p["title"]: p.get("imageinfo", []) for p in data["pages"]}
        for title in batch:
            key = title
            while key in aliases and key != aliases[key]:
                key = aliases[key]
            info = pages.get(key)
            if not info or info[0].get("mime") not in MEDIA_TYPES:
                unresolved.append(title)
                continue
            if key not in records:
                item = info[0]
                ext = {
                    k: text(v["value"]) for k, v in item.get("extmetadata", {}).items()
                }
                short = ext.get("LicenseShortName", "")
                # Public-domain notices often carry no license URL. Other unmapped notices require review.
                recognized = bool(
                    re.fullmatch(
                        r"CC0(?: 1\.0)?|CC BY(?:-SA)?(?: [\d.]+)?|Public domain",
                        short,
                        re.IGNORECASE,
                    )
                )
                records[key] = {
                    "file": key,
                    "page": item["descriptionurl"],
                    "original": item["url"],
                    "sha1": item["sha1"],
                    "width": item["width"],
                    "height": item["height"],
                    "mime": item["mime"],
                    "capture_date_as_reported": ext.get("DateTimeOriginal"),
                    "file_version_uploaded_at": item["timestamp"],
                    "artist": ext.get("Artist"),
                    "credit": ext.get("Credit"),
                    "license": short or None,
                    "license_url": ext.get("LicenseUrl"),
                    "usage_terms": ext.get("UsageTerms"),
                    "recognized_license_metadata": recognized,
                    "building_links": set(),
                }
            records[key]["building_links"].update(files[title])
    for item in records.values():
        item["building_links"] = [
            {"feature_id": fid, "from": reason}
            for fid, reason in sorted(item["building_links"])
        ]
    return records, unresolved


def discover(build, cache, limit):
    manifest, pinned, inventory = buildings(build, cache)
    http_cache = cache / "commons-photo-metadata"
    collections, files = resolve_targets(http_cache, inventory)
    status = direct_members(http_cache, collections, files, limit)
    photos, unresolved = file_metadata(http_cache, files)
    by_building = defaultdict(set)
    for filename, item in photos.items():
        for link in item["building_links"]:
            by_building[link["feature_id"]].add(filename)
    for fid, record in inventory.items():
        record["candidate_files"] = sorted(by_building[fid])
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "bounds_wsen": manifest["bounds_wsen"],
        "build_assembly_sha256": manifest["assembly_sha256"],
        "map_responses_sha256": pinned,
        "scope": "Direct OSM Wikimedia associations plus Wikidata P18, P373 and Commons category/gallery sitelinks. Membership identifies candidates. Exteriors, capture positions, overlap, condition, and independent views have not been verified by the collector. Raster formats include photographs and potentially non-photographic imagery. File licenses, license URLs, reported capture dates and file version dates are distinct.",
        "direct_file_limit_per_category": limit,
        "summary": {
            "building_features": len(inventory),
            "distinct_osm_objects": len(
                {item["osm_object"] for item in inventory.values()}
            ),
            "features_with_item_or_commons_tag": sum(
                bool(r["wikidata"] or r["wikimedia_commons"])
                for r in inventory.values()
            ),
            "features_with_candidate_files": sum(
                bool(r["candidate_files"]) for r in inventory.values()
            ),
            "distinct_osm_objects_with_candidate_files": len(
                {r["osm_object"] for r in inventory.values() if r["candidate_files"]}
            ),
            "categories": sum(title.startswith("Category:") for title in status),
            "galleries": sum(not title.startswith("Category:") for title in status),
            "unique_candidate_files": len(photos),
            "recognized_license_metadata": sum(
                f["recognized_license_metadata"] for f in photos.values()
            ),
            "license_counts": dict(
                Counter(f["license"] or "unknown" for f in photos.values())
            ),
        },
        "buildings": inventory,
        "collections": status,
        "files": photos,
        "unresolved_or_unsupported_files": unresolved,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".cache"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--per-category", type=int, default=150)
    args = cli.parse_args()
    if not 1 <= args.per_category <= 1000:
        cli.error("--per-category must be between 1 and 1000")
    report = discover(args.build, args.cache, args.per_category)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report["summary"], sort_keys=True))
