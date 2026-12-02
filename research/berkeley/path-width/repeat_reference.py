"""Bound 2020 manual-reference repeatability with independently interpreted 2017 city imagery."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from reference import HERE, OUT, URL, chip, sheets
from paths import REGIONS, digest

OLDER = URL.replace("2020_3in", "2017_3in")


def main():
    rows = json.loads((HERE / "evaluation.json").read_bytes())["cases"]
    stations = []
    for reg in REGIONS:
        source = {
            t["id"]: t for t in json.loads((OUT / (reg + "-sample.json")).read_bytes())
        }
        for clear, limit in ((True, 4), (False, 2)):
            cases = [
                r
                for r in rows
                if r["region"] == reg
                and ((r["left"] is not None and r["right"] is not None) == clear)
            ]
            byhash = sorted(
                cases, key=lambda r: digest("path-reference-repeat/" + reg + r["id"])
            )
            for r in byhash[:limit]:
                stations.append(source[r["id"]])
    stations.sort(key=lambda r: digest("new-blind-order/" + r["region"] + r["id"]))
    folder = OUT / "reference-2017"
    fn = partial(chip, source_url=OLDER, target_folder=folder)
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(fn, stations))
    sheets(records, target_folder=folder)
    (HERE / "repeat-reference-manifest.json").write_text(
        json.dumps(
            {
                "source": OLDER,
                "method": "SHA256 fixed-order sample, up to four previously visible and two previously incomplete per region, shuffled before independently labeling original 2017 chips. Construction parameters frozen; single interpreter, different acquisition. Real redevelopment is possible.",
                "stations": records,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
