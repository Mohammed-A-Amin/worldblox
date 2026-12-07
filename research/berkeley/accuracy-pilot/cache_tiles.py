"""Write content-addressed per-tile wall and placement receipts."""
import hashlib
import json
from pathlib import Path

from worldblox.export import write_json


def cache_tiles(site, recipe):
    keys={row["id"]:row["tile"] for row in recipe["walls"]}
    for tile in sorted(set(keys.values())):
        data=dict(tile=tile,source_hash=recipe["sourceHash"],
            reference_revision=recipe["vision"]["revision"],
            walls=[w for w in recipe["walls"] if w["tile"]==tile],
            placements=[p for p in recipe["placements"] if keys[p["wall"]]==tile])
        digest=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
        out=Path(site)/"facade-tiles"
        out.mkdir(exist_ok=True)
        write_json(out/(tile+".json"),dict(cache_sha256=digest,**data))
