"""Freeze a bounded sequence-density check using camera indices only."""

import gzip
import json
from collections import defaultdict

from shortlist import HERE, KARTA


def main():
    catalog = json.loads(gzip.decompress(KARTA.read_bytes()))
    rows = [dict(zip(catalog["columns"], row)) for row in catalog["rows"]]
    by_id = {r["id"]: r for r in rows}
    endpoints = json.loads((HERE / "anchored-shortlist.json").read_bytes())["chosen"]
    spans = defaultdict(list)
    for r in endpoints:
        spans[r["sequence"]].append(int(by_id[r["id"]]["sequenceIndex"]))
    selected = []
    for sequence, indices in sorted(spans.items()):
        start, end = sorted(indices)
        candidates = [
            r
            for r in rows
            if r["sequenceId"] == sequence
            and r["shotDate"] < "2019"
            and start < int(r["sequenceIndex"]) < end
        ]
        for fraction in (0.25, 0.5, 0.75):
            station = start + fraction * (end - start)
            r = min(
                candidates,
                key=lambda r: (
                    abs(int(r["sequenceIndex"]) - station),
                    int(r["sequenceIndex"]),
                ),
            )
            candidates.remove(r)
            selected.append(
                {
                    "id": r["id"],
                    "sequence": sequence,
                    "sequence_index": int(r["sequenceIndex"]),
                    "fraction": fraction,
                    "endpoints": [start, end],
                }
            )
    (HERE / "bridge-split.json").write_text(
        json.dumps({"chosen": selected}, indent=1, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
