"""Find building-specific entrance and frontage photos in Berkeley's accessibility directory."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import urljoin, urlparse

from campus_references import fetch
from catalogue_campus_photos import named_candidates, normalized
from realism_study import read
from worldblox.export import write_json


SOURCE = "https://odac.berkeley.edu/wayfinding/campus-buildings"
DOMAIN = urlparse(SOURCE).hostname
PREFIX = urlparse(SOURCE).path + "/"
OUTSIDE = re.compile(r"exterior|façade|facade|front side|\b(?:north|south|east|west)\b|outside|stairs|ramp", re.I)
NON_GROUND = re.compile(r"interior|restroom|toilet|elevator cab|inside the building|aerial view|from above", re.I)


class Directory(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = {}
        self.images = {}
        self.link = None
        self.link_text = []

    def handle_starttag(self, tag, attributes):
        a = dict(attributes)
        if tag == "a":
            self.link = None
            link = urljoin(SOURCE, a.get("href", ""))
            parsed = urlparse(link)
            if parsed.hostname == DOMAIN and parsed.path.startswith(PREFIX):
                self.link = link
                self.link_text = []
        if tag == "img" and a.get("alt"):
            image = urljoin(SOURCE, a.get("src", ""))
            parsed = urlparse(image)
            if parsed.hostname == DOMAIN and parsed.path.startswith("/sites/default/files/"):
                self.images[image] = a["alt"].strip()

    def handle_data(self, data):
        if self.link:
            self.link_text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.link:
            label = " ".join("".join(self.link_text).split())
            self.link = self.link.rstrip("/")
            if label.startswith("Read more about "):
                self.links[self.link] = label.removeprefix("Read more about ")
            self.link = None


def parse(raw):
    page = Directory()
    page.feed(raw.decode())
    return page


def cached_page(url, folder):
    name = urlparse(url).path.rsplit("/", 1)[-1]
    path = folder/(name + ".html")
    if not path.exists():
        path.write_bytes(fetch(url))
    return path.read_bytes()


def collect(catalogue, folder):
    folder.mkdir(parents=True, exist_ok=True)
    directory = parse(cached_page(SOURCE, folder))
    if not directory.links:
        raise ValueError("Campus accessibility directory has no building links")
    index = defaultdict(list)
    for url, name in directory.links.items():
        for alias in named_candidates(name) or [name]:
            index[normalized(alias)].append(url)
    urls = defaultdict(list)
    for fid, building in catalogue["buildings"].items():
        name = building["name"]
        aliases = named_candidates(name) if name else ()
        matches = {url for alias in aliases for url in index[normalized(alias)]}
        if len(matches) == 1:
            url, = matches
            urls[url].append(fid)

    def check(url):
        try:
            raw = cached_page(url, folder)
            images = parse(raw).images
        except (OSError, ValueError) as error:
            return url, {"error": str(error)}
        entries = [
            dict(url=image, alt=description, exterior_cue=bool(OUTSIDE.search(description)),
                 license_status="reference only until independent permission is confirmed")
            for image, description in sorted(images.items())
            if image not in directory.images and not NON_GROUND.search(description)
        ]
        return url, dict(html_sha256=sha256(raw).hexdigest(), images=entries)

    with ThreadPoolExecutor(max_workers=6) as workers:
        results = dict(workers.map(check, sorted(urls)))
    for url, data in results.items():
        data.update(features=urls[url], page_title=directory.links[url])
    found = [r for r in results.values() if any(p["exterior_cue"] for p in r.get("images", ()))]
    return dict(source=SOURCE, matched_features=sum(map(len, urls.values())), pages=len(results),
                available_exterior_candidates=sum(p["exterior_cue"] for r in found for p in r["images"]),
                features_with_exterior_cues=sum(len(r["features"]) for r in found),
                results=results, limits="Image text supplies leads only. Check the actual view and date before tracing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("catalogue", "directory_snapshot", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = collect(read(args.catalogue), args.directory_snapshot)
    write_json(args.output, report)
    print(report["features_with_exterior_cues"], "matched features with exterior photo descriptions")
