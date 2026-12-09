"""Match UC Berkeley's public map reference images to modeled building names."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from benchmark_native import read
from worldblox.export import write_json

SOURCE = "https://www.berkeley.edu/map/"
# Renames and alternate names shared with the institution's map directory.
ALIASES = {
    "the campanile sather tower": "campanile sather tower",
    "chou hall north academic building": "chou hall",
    "berkeley art museum pacific film archive": "berkeley art museum and pacific film archive",
}


def normalize(text):
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    clean = " ".join(re.findall(r"[a-z0-9]+", plain.casefold()))
    return ALIASES.get(clean, clean)


class CampusMap(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current = None
        self.records = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "li" and values.get("class") == "map__listing__item":
            self.current = {}
        if self.current is None:
            return
        if tag == "img" and values.get("alt", "").startswith("Image of "):
            url = values.get("src", "")
            if urlparse(url).hostname == "www.berkeley.edu":
                self.current.update(title=values["alt"].removeprefix("Image of "),url=url)
        elif tag == "a" and values.get("href","").startswith(SOURCE):
            self.current.setdefault("page",values["href"])

    def handle_endtag(self, tag):
        if tag == "li" and self.current is not None:
            if {"title","page","url"} <= self.current.keys():
                self.records.append(self.current)
            self.current = None


def index(manifest, raw):
    directory = CampusMap()
    directory.feed(raw.decode("utf-8"))
    by_name = defaultdict(dict)
    for record in directory.records:
        by_name[normalize(record["title"])][record["url"]] = record
    if not by_name:
        raise ValueError("No images are listed in the official campus directory")
    matches, gaps = {}, []
    for feature in manifest["features"]:
        name = feature["name"]
        choices = list(by_name.get(normalize(name), {}).values()) if name else []
        if len(choices) == 1:
            matches[feature["id"]] = {**choices[0], "mapped_name": name, "elevation": None,
                "usage": "Visual reference only. Exact depicted elevation and reuse rights are unverified."}
        else:
            gaps.append({"id": feature["id"],"name":name,
                         "status": "ambiguous directory images" if choices else "no exact directory match"})
    return dict(source=SOURCE, source_html_sha256=sha256(raw).hexdigest(), directory_images=len(directory.records),
                building_features=len(manifest["features"]), matched=len(matches), paths=matches,
                unmatched=dict(Counter(g["status"] for g in gaps)), gaps=gaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--html",type=Path,help="Replay a frozen map HTML snapshot")
    args = parser.parse_args()
    if args.html is None:
        request = Request(SOURCE, headers={"User-Agent": "Worldblox university research"})
        with urlopen(request,timeout=45) as source:
            raw = source.read()
    else:
        raw = args.html.read_bytes()
    result = index(read(args.manifest),raw)
    write_json(args.output,result)
    print(f"{result['matched']} exact building-name image matches across {result['building_features']} mapped features")
