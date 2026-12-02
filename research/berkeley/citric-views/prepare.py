"""Inventory the author archive and freeze disjoint source/held-out camera positions."""

import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

HERE = Path(__file__).resolve().parent
BUILD = Path("build/citric-views")
ORIGIN = "https://people.eecs.berkeley.edu/~yang/software/CITRIC/BMW.zip"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    p = BUILD / "BMW.zip"
    raw = hashlib.sha256(p.read_bytes()).hexdigest()
    names = Counter()
    dims = Counter()
    exif = Counter()
    selected = []
    files = Counter()
    target = BUILD / "source-images"
    target.mkdir(exist_ok=True)
    with ZipFile(p) as z:
        assert z.testzip() is None
        for full in z.namelist():
            if (
                not full.startswith("BMW/")
                or full.endswith("/")
                or "/.DS_Store" in full
            ):
                continue
            files[Path(full).suffix.lower()] += 1
            m = re.fullmatch(
                r"BMW/(?P<scene>[^/]+)/(?P<sensor>\d{2})/(?P<vantage>\d{4})\.jpg", full
            )
            if m is None:
                raise ValueError(full)
            name = m["scene"]
            data = z.read(full)
            names[name] += 1
            im = Image.open(io.BytesIO(data))
            dims[str(im.size)] += 1
            exif.update(str(k) for k in im.getexif())
            if name == "california":
                sha = hashlib.sha1(data).hexdigest()
                (target / (sha + ".jpg")).write_bytes(data)
                selected.append(
                    {
                        "file": full,
                        "sha1": sha,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "sensor": int(m["sensor"]),
                        "vantage": int(m["vantage"]),
                        "original": ORIGIN,
                    }
                )
    assert (
        len(selected) == 80
        and len({(r["sensor"], r["vantage"]) for r in selected}) == 80
    )
    reserved = [r for r in selected if (r["vantage"] + 1) % 4 == 0]
    for arm in ("center", "rig"):
        construction = [
            r
            for r in selected
            if r not in reserved and (arm == "rig" or r["sensor"] == 2)
        ]
        write(
            HERE / f"{arm}-split.json",
            {
                "feature_id": "California Hall",
                "construction": construction,
                "reserved_for_future_review": reserved,
                "source_archive_sha256": raw,
                "protocol_sha256": hashlib.sha256(
                    (HERE / "PROTOCOL.md").read_bytes()
                ).hexdigest(),
            },
        )
    write(
        HERE / "inventory.json",
        {
            "archive_url": ORIGIN,
            "archive_bytes": p.stat().st_size,
            "sha256": raw,
            "source_jpegs_by_scene": dict(names),
            "image_sizes": dict(dims),
            "real_member_file_suffixes": dict(files),
            "exif_tag_counts": dict(exif),
            "camera_ids": sorted({r["sensor"] for r in selected}),
            "withheld_vantage_indices_0_based": sorted(
                {r["vantage"] for r in reserved}
            ),
        },
    )
    print(
        "Total images",
        sum(names.values()),
        "named locations",
        len(names),
        "sizes",
        dims,
        "EXIF",
        exif,
        flush=True,
    )


if __name__ == "__main__":
    main()
