"""Archive and restore complete, unmodified detailed Studio places with streaming Zstandard."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def stream_sha256(stream):
    state = hashlib.sha256()
    while block := stream.read(1 << 20):
        state.update(block)
    return state.hexdigest()


def digest(file):
    with file.open("rb") as stream:
        return stream_sha256(stream)


def restored_sha256(archive):
    with subprocess.Popen(["zstd", "-dcq", "--", archive], stdout=subprocess.PIPE) as proc:
        value = stream_sha256(proc.stdout)
        if proc.wait():
            raise ValueError(f"Invalid or truncated Zstandard archive: {archive}")
    return value


def _install(temp, target):
    # A competing writer may finish first. Never overwrite a different artifact.
    try:
        os.link(temp, target)
    except FileExistsError:
        if digest(temp) != digest(target):
            raise FileExistsError(f"Different output already exists: {target}") from None


def archive_place(place, output):
    """Compress one original XML place without touching its scripts, geometry or metadata."""
    place, output = Path(place), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source_hash = digest(place)
    if output.exists():
        if restored_sha256(output) != source_hash:
            raise FileExistsError(f"Existing archive restores to a different place: {output}")
    else:
        with tempfile.NamedTemporaryFile(dir=output.parent) as temp:
            subprocess.run(["zstd", "-6cq", "--", place], stdout=temp, check=True)
            temp.flush()
            if restored_sha256(temp.name) != source_hash:
                raise ValueError(f"Round-trip checksum differed for {place}")
            _install(Path(temp.name), output)
    return {"place_sha256": source_hash, "archived_sha256": digest(output),
            "place_bytes": place.stat().st_size, "archived_bytes": output.stat().st_size}


def restore_place(archive, output, expected):
    """Materialize one playable district, verifying the byte-for-byte compiler output."""
    archive, output = Path(archive), Path(output)
    if output.exists():
        if digest(output) != expected:
            raise FileExistsError(f"Different file already exists: {output}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent) as temp:
        subprocess.run(["zstd", "-dcq", "--", archive], stdout=temp, check=True)
        temp.flush()
        if digest(Path(temp.name)) != expected:
            raise ValueError(f"Restored bytes differ from the place checksum: {archive}")
        _install(Path(temp.name), output)
    return output



def district_at(records, longitude, latitude):
    # Our common grid increases east and south. A shared edge belongs to the
    # district starting there, with a closed-edge fallback for the outer coast.
    inside = []
    touching = []
    for record in records:
        west, south, east, north = record["bounds_wsen"]
        if west <= longitude <= east and south <= latitude <= north:
            touching.append(record["id"])
            if longitude < east and latitude > south:
                inside.append(record["id"])
    if not touching:
        raise ValueError(f"No generated district covers longitude {longitude}, latitude {latitude}")
    return min(inside or touching)


def restore_from_index(index, district_id, output):
    root = index.resolve().parent
    records = json.loads(index.read_bytes())["districts"]
    matches = [r for r in records if r["id"] == district_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one district named {district_id!r}, found {len(matches)}")
    return restore_record(root, matches[0], output)


def restore_record(root, record, output):
    archive = (root / record["archive"]).resolve()
    if not archive.is_relative_to(root):
        raise ValueError("District archive is outside the city index")
    return restore_place(archive, output, record["place_sha256"])


def restore_all(index, directory):
    data = json.loads(index.read_bytes())
    records = data["districts"]
    ids = {row["id"] for row in records}
    if len(ids) != len(records) or len(ids) != data["selection_count"] or data["failure_count"]:
        raise ValueError("A complete district index is required to restore the whole city")
    root = index.resolve().parent
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    needed = 0
    for record in records:
        output = (directory / (record["id"] + ".rbxlx")).resolve()
        if output.parent != directory:
            raise ValueError("District filename is outside the requested output directory")
        if not output.exists():
            needed += record["place_bytes"]
    if needed > shutil.disk_usage(directory).free:
        raise OSError(f"Restoring the remaining native places requires {needed:,} free bytes")
    for record in records:
        restore_record(root, record, directory / (record["id"] + ".rbxlx"))
    return len(records)


def city_transform(manifest, frame):
    """Map district Studio coordinates onto a shared metric frame, including local datum."""
    from worldblox.grid import Grid

    grid = Grid(manifest["bounds_wsen"])
    east, elevation, south = manifest["assembled_origin_east_up_south_m"]
    x, z = frame.project(*grid.lonlat(east, south))
    x1, z1 = frame.project(*grid.lonlat(east + 1, south + 1))
    scale = manifest["meters_per_stud"]
    return {"shared_origin_studs": [float(x/scale), float(elevation/scale), float(z/scale)],
            "local_to_shared_scale": [float(x1-x), 1.0, float(z1-z)]}


def district_record(build, archive, frame_bounds):
    """Archive the generator's verified place and return one record for a shared city index."""
    from worldblox.grid import Grid

    build, archive = Path(build), Path(archive)
    evidence=json.loads((build/"Generation evidence.json").read_bytes())
    if evidence["geometry_path"] != "compiler to native MeshParts" or len(evidence["studio_places"]) != 1:
        raise ValueError(f"Expected one detailed native city place in {build}")
    receipt=evidence["studio_places"][0]
    place=build/receipt["path"]
    if digest(place) != receipt["sha256"]:
        raise ValueError(f"Place differs from the compiler receipt: {place}")
    geometry=json.loads((build/"Rebuilt"/"geometry"/"manifest.json").read_bytes())
    state=archive_place(place,archive)
    ids={row["id"]:bool(row["clipped_at_selection"]) for row in geometry["features"]}
    if len(ids) != len(geometry["features"]) or len(ids) != evidence["tile_checks"]["unique_building_features"]:
        raise ValueError(f"Source component count differs from the generator check in {build}")
    provenance={"bounds_wsen":geometry["bounds_wsen"],"features":ids,
                "facade_modules":evidence["facade_modules"],"tiles":len(geometry["tiles"]),
                "place_sha256":state["place_sha256"], "source_manifest_sha256":evidence["source_manifest_sha256"]}
    sidecar=archive.with_suffix(archive.suffix+".sources.json")
    with tempfile.NamedTemporaryFile(dir=archive.parent) as temp:
        temp.write(json.dumps(provenance,sort_keys=True,separators=(",",":")).encode())
        temp.flush()
        _install(Path(temp.name),sidecar)
    return {**state,**city_transform(geometry,Grid(frame_bounds)), "bounds_wsen":geometry["bounds_wsen"],
            "original_filename":place.name, "meters_per_stud":geometry["meters_per_stud"],
            "facade_modules":evidence["facade_modules"],"tiles":len(geometry["tiles"]),
            "unsupported_facade_modules":evidence["unsupported_facade_modules"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    pack=subs.add_parser("archive")
    pack.add_argument("place",type=Path)
    pack.add_argument("archive",type=Path)
    unpack=subs.add_parser("restore")
    unpack.add_argument("archive",type=Path)
    unpack.add_argument("output",type=Path)
    unpack.add_argument("--sha256",required=True)
    lookup=subs.add_parser("restore-index")
    lookup.add_argument("index",type=Path)
    lookup.add_argument("district")
    lookup.add_argument("output",type=Path)
    at=subs.add_parser("restore-at", help="Restore the district containing a WGS84 location")
    at.add_argument("index",type=Path)
    at.add_argument("longitude",type=float)
    at.add_argument("latitude",type=float)
    at.add_argument("output",type=Path)
    all_places=subs.add_parser("restore-all", help="Restore all native Studio places in one folder")
    all_places.add_argument("index",type=Path)
    all_places.add_argument("directory",type=Path)
    args=parser.parse_args()
    if not shutil.which("zstd"):
        parser.error("The zstd command-line tool is required on PATH")
    if args.command=="archive":
        print(json.dumps(archive_place(args.place,args.archive),indent=2))
    elif args.command=="restore-index":
        print(restore_from_index(args.index,args.district,args.output))
    elif args.command=="restore-at":
        district = district_at(json.loads(args.index.read_bytes())["districts"], args.longitude, args.latitude)
        print(restore_from_index(args.index,district,args.output))
    elif args.command=="restore-all":
        print(f"Verified {restore_all(args.index,args.directory)} native places in {args.directory}")
    else:
        print(restore_place(args.archive,args.output,args.sha256))


if __name__=="__main__":
    main()
