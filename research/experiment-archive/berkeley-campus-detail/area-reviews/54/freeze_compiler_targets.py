"""Freeze exact placements in the verified Doe package without using numeric mesh keys."""
from hashlib import file_digest
import json
from pathlib import Path

from audit_native_walls import streamed_values
from benchmark_native import once, read
from worldblox.export import write_json

here = Path("build/berkeley-campus-detail/area-reviews/54")
bundle = read(here/"native-delta.json")
expected = set(bundle["suppress_placement_ids"])
place = once(here.parent.parent/"ground-photo-campus-v2")
placements = {}
for parts,payload in streamed_values(place,{"LocalFacadePlacements","FacadeBatches"}):
    data = json.loads(payload)
    if parts[0]=="LocalFacadePlacements":
        data = data["modules"]
    for row in data:
        if row["id"] in expected:
            if row["id"] in placements:
                raise ValueError("Duplicate baseline placement")
            placements[row["id"]] = row
assert placements.keys() == expected
with place.open("rb") as stream:
    source_hash = file_digest(stream,"sha256").hexdigest()
write_json(here/"compiler-targets.json",{"verified_with_place_sha256":source_hash,"placements":placements})
