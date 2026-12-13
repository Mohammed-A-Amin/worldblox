"""Apply the existing surveyed roof fitter to unmodified eligible campus roofs."""
import argparse
from base64 import b64decode
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import once, read
from fit_surveyed_roofs import HERE, SOURCES, fit
from merge_checked_native import field, group_bytes, open_mapping, packed_group, serialized, write_with_edits
from native_doe_north_portico import _verify_mesh
from surveyed_crossings import checksum
from worldblox.export import write_json
from worldblox.studio import put_bytes

ROOT = HERE.parents[1]
ROOF = re.compile(r"r\d+_c\d+_([wr][\d.]+)_\d+_\d+_\d+_building-roof-finish$")
ACTIVE_OR_LANDMARK = {
    "w25887540", "w24025438", "w24025437", "w24024503", "w24024508", "w24024501",
    "w24024509", "w24024512", "w24024353", "w24025037", "w24025052", "w24025042",
    "w24024499.0", "w24024507.0", "w24025051.0", "w473598398", "w24025430",
    "w24025046", "w35894521", "w24024671", "r21101411", "r21101300", "r18934",
    "r94099", "w874446648", "w874446647", "r7981332", "r6411209",
}


def buffer_at(place, key):
    root = ET.fromstring(group_bytes(place, "Geometry", key))
    data = root.findall("Item/Properties/string[@name='Value']")
    return b64decode("".join(row.text for row in data), validate=True)


def candidates(stage, metadata, held_only=False):
    manifest = read(stage/"Rebuilt/geometry/manifest.json")
    source = ROOT/"ground-photo-campus-v11-verified"
    previous = read(once(source).with_name("conversion.json"))
    old = {row["key"]: row for row in previous["meshes"]}
    ledger = read(Path("build/berkeley-release-replay/buildings.json"))
    studies = {row["id"]: row.get("independent_roof") or {} for row in ledger["features"]}
    features = {row["id"]: row for row in manifest["features"]}
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    working = set(ACTIVE_OR_LANDMARK)
    for worker in read(ROOT/"area-reviews/construction-wave-110-129.json"):
        working.update(worker["features"])
    held = {}
    if held_only:
        held = read(stage/"roof-survey-expansion.json")["held"]
        for worker in read(ROOT/"area-reviews/construction-wave-131-150.json"):
            working.update(worker["features"])
    ids = [ROOF.fullmatch(row["node"]) for row in metadata["meshes"]]
    count = Counter(match[1] for match in ids if match)
    for row, match in zip(metadata["meshes"], ids):
        if match is None:
            continue
        fid = match[1]
        if held_only and held.get(fid, {}).get("result") != "unsupported steep spikes":
            continue
        study, building = studies.get(fid, {}), features[fid]
        pieces = building["pieces"]
        if (fid in working or count[fid] != 1 or row != old.get(row["key"])
                or len(row["counts"]) != 3 or building.get("clipped_at_selection")
                or any(piece.get("surface_predates_building") for piece in pieces)):
            continue
        if (study.get("status") != "measured"
                or study.get("earlier_elevated_return_sites", 0) < 45
                or study.get("ground_mad_m", 1) > .15
                or study.get("p90_absolute_m", 0) < .30):
            continue
        if all((Path(".cache/return-roofs-campus")/f"{fid}-{period}.npy").is_file()
               for period in ("primary", "reference")):
            yield fid, building["name"] or fid, row, origin, study["older_minus_primary_ground_m"]


def apply(build, receipt, held_only=False):
    place = once(build)
    sidecar = place.with_name("conversion.json")
    with open_mapping(place) as src:
        start, end, metadata = field(src, "manifest")
        if read(sidecar) != {"place": place.name, **metadata}:
            raise ValueError("Matched sidecar required")
        pending = list(candidates(build, metadata, held_only=held_only))
        tasks = [(fid, name, row, buffer_at(src, row["key"]), origin, datum)
                 for fid, name, row, origin, datum in pending]
    print(f"{len(tasks)} eligible unmodified roofs", flush=True)
    changes, accepted, held = {}, [], {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for task, (name, result) in zip(tasks, pool.map(partial(fit, cap_steep=held_only), tasks)):
            fid = task[0]
            if not isinstance(result, tuple):
                held[fid] = {"name": name, "result": result}
                continue
            row, blob, grade = result
            _verify_mesh(row, blob, metadata)
            changes[row["key"]] = (row, blob)
            accepted.append(grade)
            print(fid, name, grade["independent_roof"], flush=True)
    if not changes:
        write_json(receipt, {"screened_mapped_roofs": len(tasks), "accepted": [], "held": held})
        return
    metadata["meshes"] = [changes[row["key"]][0] if row["key"] in changes else row
                          for row in metadata["meshes"]]
    metadata["triangles"] = sum(row["faces"] for row in metadata["meshes"])
    digest = checksum(place)
    with open_mapping(place) as src, tempfile.TemporaryDirectory(dir=place.parent) as dest:
        edits = [(start, end, serialized(metadata))]
        for key, (_, data) in changes.items():
            holder = ET.Element("folder")
            put_bytes(holder, key, data)
            a, b = packed_group(src, "Geometry", key)
            edits.append((a, b, ET.tostring(holder[0])))
        candidate, new_sidecar = Path(dest)/place.name, Path(dest)/sidecar.name
        write_with_edits(src, candidate, edits)
        with open_mapping(candidate) as output:
            if field(output, "manifest")[2] != metadata:
                raise ValueError("Roof metadata failed to reopen")
            for key, (_, data) in changes.items():
                if buffer_at(output, key) != data:
                    raise ValueError(f"Roof data failed to reopen at {key}")
        write_json(new_sidecar, {"place": place.name, **metadata})
        output_sha = checksum(candidate)
        candidate.replace(place)
        new_sidecar.replace(sidecar)
    write_json(receipt, {
        "input_place_sha256": digest, "place_sha256": output_sha,
        "sources": SOURCES, "screened_mapped_roofs": len(tasks), "accepted": accepted,
        "held": held, "scope": "Existing roof surface inside measured eaves, with existing collision and materials.",
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("build", type=Path)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--held-only", action="store_true")
    opts = cli.parse_args()
    apply(opts.build, opts.receipt, held_only=opts.held_only)
