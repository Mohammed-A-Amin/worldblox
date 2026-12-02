"""Freeze the two identified camera shortlists using only GPS sequence metadata."""

import gzip
import hashlib
import json
from pathlib import Path

from worldblox.export import write_json

HERE = Path(__file__).resolve().parent
INVENTORY = HERE.parent / "kartaview-camera-metadata.json.gz"
SEQUENCES = {
    "w312181848": ("Delta Kappa Epsilon", ["332129535", "332134473"], "556857582"),
    "w24026114": ("Donner Laboratory", ["332130133"], "521244705"),
}

if __name__ == "__main__":
    meta = json.loads(gzip.decompress(INVENTORY.read_bytes()))
    rows = [dict(zip(meta["columns"], row)) for row in meta["rows"]]
    byid = {r["id"]: r for r in rows}
    sites = {}
    for fid, (name, construction, reserved) in SEQUENCES.items():
        groups = []
        for anchor in construction + [reserved]:
            base = byid[anchor]
            snippet = [
                r
                for r in rows
                if r["sequenceId"] == base["sequenceId"]
                and abs(int(r["sequenceIndex"]) - int(base["sequenceIndex"])) <= 2
            ]
            assert len(snippet) == 5
            groups.append(
                {
                    "role": "reserved_2019"
                    if anchor == reserved
                    else "construction_2018",
                    "anchor": anchor,
                    "frames": sorted(snippet, key=lambda r: int(r["sequenceIndex"])),
                }
            )
        sites[fid] = {"name": name, "groups": groups}
    write_json(
        HERE / "split.json",
        {
            "metadata_sha256": hashlib.sha256(INVENTORY.read_bytes()).hexdigest(),
            "selection": "Five contiguous frames per preselected anchor. Construction uses 2018 sequences only. The 2019 capture session is reserved for localization and never used for fitting structure.",
            "sites": sites,
        },
    )
