"""Check collection extents in the international 3D city model catalog."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

import requests

root = "https://storage.googleapis.com/city3d-stac/catalog.json"
here = Path(__file__).resolve().parent
boxes = json.loads((here.parent / "global-height-prior/regions.json").read_bytes())[
    "evaluation"
]


def read(url):
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    return response.json()


def overlaps(b, c):
    if len(c) == 6:
        c = [c[0], c[1], c[3], c[4]]
    return b[0] < c[2] and b[2] > c[0] and b[1] < c[3] and b[3] > c[1]


def check(url):
    data = read(url)
    regions = [
        k
        for k, b in boxes.items()
        if any(overlaps(b, c) for c in data["extent"]["spatial"]["bbox"])
    ]
    if not regions:
        return []
    return [
        {
            "region": k,
            "collection": data["id"],
            "catalog_url": url,
            "item_links": sum(l["rel"] == "item" for l in data["links"]),
        }
        for k in regions
    ]


if __name__ == "__main__":
    urls = [
        urljoin(root, l["href"]) for l in read(root)["links"] if l["rel"] == "child"
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        hits = [h for group in pool.map(check, urls) for h in group]
    report = {"collections_checked": len(urls), "overlapping_collection_extents": hits}
    print(report)
    (here / "catalog-coverage.json").write_text(json.dumps(report, indent=2) + "\n")
