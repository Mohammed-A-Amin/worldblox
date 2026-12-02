"""Run the existing seeded COLMAP camera fitter on the four frozen street originals."""

import hashlib
import json
import os
import sys
from metadata import HERE, OUT
from tools.reconstruct_views import reconstruct


def main():
    input_files = []
    cache = OUT / "colmap-cache"
    cache.mkdir(exist_ok=True)
    rows = json.loads((HERE / "street-observations.json").read_bytes())
    bridge = "--bridge" in sys.argv
    prefix = "colmap-bridge" if bridge else "colmap"
    if bridge:
        rows.extend(json.loads((HERE / "bridge-observations.json").read_bytes()))
    for row in rows:
        raw = OUT / "street" / (row["id"] + ".jpg")
        digest = hashlib.sha1(raw.read_bytes()).hexdigest()
        if hashlib.sha256(raw.read_bytes()).hexdigest() != row["frame_sha256"]:
            raise ValueError("Street source mismatch")
        dst = cache / (digest + ".jpg")
        if not dst.exists():
            os.link(raw, dst)
        input_files.append(
            {"sha1": digest, "file": row["id"] + ".jpg", "original": row["metadata"]}
        )
    reserved = json.loads((HERE / "independent-images.json").read_bytes())
    packet = OUT / (prefix + "-packet.json")
    packet.write_text(
        json.dumps(
            {
                "feature_id": "r945393",
                "construction": input_files,
                "reserved_for_future_review": reserved,
            },
            sort_keys=True,
            indent=1,
        )
        + "\n"
    )
    out = reconstruct(packet, cache, OUT / (prefix + "-model"))
    (HERE / ("bridge-colmap.json" if bridge else "street-colmap.json")).write_text(
        json.dumps(out, sort_keys=True, indent=1) + "\n"
    )
    print(out)


if __name__ == "__main__":
    main()
