"""Extract only the independently checked Bancroft eave rows from the v2 trial."""

import base64
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_native_walls import once, streamed_values


OUT = Path(__file__).resolve().parent
V2 = OUT.parents[1] / "ground-photo-campus-v2"


def packed(place, wanted=()):
    [(_, raw)] = streamed_values(place, {"manifest"})
    metadata = json.loads(raw)
    pieces = {key: [] for key in wanted}
    if wanted:
        for (_, key, number), payload in streamed_values(place, {"Geometry"}, keys=pieces):
            pieces[key].append((number, payload))
    blobs = {key: base64.b64decode("".join(value for _, value in sorted(parts)), validate=True)
             for key, parts in pieces.items()}
    return {item["key"]: item for item in metadata["meshes"]}, blobs


def placements(source, removed):
    found = {}
    for parts, payload in streamed_values(source, {"LocalFacadePlacements", "FacadeBatches"}):
        decoded = json.loads(payload)
        for row in decoded["modules"] if parts[0] == "LocalFacadePlacements" else decoded:
            if row["id"] in removed:
                if row["id"] in found:
                    raise ValueError(f"Repeated source placement {row['id']}")
                found[row["id"]] = row
    if found.keys() != removed:
        raise ValueError("Missing archived Bancroft placements")
    return found


def without_key(row):
    return {key: value for key, value in row.items() if key != "key"}


def run():
    source = once(V2)
    trial = OUT / "Bancroft East Eave Candidate.rbxlx"
    delta = json.loads((OUT / "native-face-delta.json").read_bytes())
    readback = json.loads((OUT / "native-readback.json").read_bytes())
    verification = json.loads((OUT / "verification.json").read_bytes())
    old, old_blobs = packed(source, delta["nodes"])
    keys = [*delta["nodes"], *readback["added_nodes"]]
    new, blobs = packed(trial, keys)
    used = {key: f"geometry/{index}.bin" for index, key in enumerate(keys)}
    for key, row in delta["nodes"].items():
        if sha256(old_blobs[key]).hexdigest() != row["source_payload_sha256"]:
            raise ValueError("The Bancroft source no longer matches the checked delta")
    records = dict(
        bounds_wsen=[-122.267,37.8681,-122.2492,37.8754],
        meters_per_stud=delta["meters_per_stud"], origin=delta["origin_east_up_south_m"],
        replaced=[dict(source=without_key(old[key]), source_sha256=row["source_payload_sha256"],
                       remove_faces=row["remove_faces_zero_based"], replacement=without_key(new[key]),
                       file=used[key], sha256=sha256(blobs[key]).hexdigest())
                  for key,row in delta["nodes"].items()],
        added=[dict(replacement=without_key(new[key]), file=used[key], sha256=sha256(blobs[key]).hexdigest())
               for key in readback["added_nodes"]],
        placements=placements(source, set(delta["remove_module_instances"])),
        verification=verification,
    )
    destination = OUT / "native-bancroft-eave.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr(ZipInfo("replay.json"), json.dumps(records, sort_keys=True, allow_nan=False), ZIP_DEFLATED)
        for key, path in used.items():
            bundle.writestr(ZipInfo(path), blobs[key], ZIP_DEFLATED)
    print(destination, sha256(destination.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    run()
