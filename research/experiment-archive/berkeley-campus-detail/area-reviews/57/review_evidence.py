"""Reopen the v2 native meshes and the existing west-facade evidence."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from PIL import Image

ROOT = Path("build/berkeley-campus-detail")
OUT = ROOT / "area-reviews/57"
V2 = ROOT / "ground-photo-campus-v2"
OBS = Path("build/wall-observability")
PHOTO = ROOT / "accessibility-photos"
EDGE_IDS = ("r6415953-e0014", "r6415953-e0016", "r6415953-e0021")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hash_stream(stream)


def hash_stream(stream):
    result = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def wall_faces(triangles, edge):
    plan = triangles[..., [0, 2]] - edge["start"]
    stations = plan @ edge["axis"]
    offsets = plan @ edge["outward"]
    on_plane = (abs(offsets) < 0.02).all(axis=1)
    on_segment = (stations.max(axis=1) > .02) & (stations.min(axis=1) < edge["length_m"] - .02)
    matches = np.flatnonzero(on_plane & on_segment & (np.ptp(triangles[:, :, 1], axis=1) > .01))
    if not len(matches):
        return None
    return {
        "face_indices": matches.tolist(),
        "bounds_station_offset_elevation_m": [
            [values[matches].min().item(), values[matches].max().item()]
            for values in (stations, offsets, triangles[:, :, 1])
        ],
    }


def survey_bins(points):
    """Describe low facade returns without treating vegetation or foreground as wall."""
    station, depth, elevation, classification, _, _ = points.T
    bins = []
    for lower in range(0, int(station.max()), 2):
        low = (station >= lower) & (station < lower + 2) & (elevation >= 100) & (elevation < 103)
        eligible = low & np.isin(classification, [1, 6])
        support = depth[eligible]
        bins.append({
            "station_bin_m": [lower, lower + 2],
            "count": len(support),
            "positive_offset_gt_0p3_m": int((support > .3).sum()),
            "depth_p10_median_p90_m": np.quantile(support, [.1, .5, .9]).round(3).tolist() if len(support) else None,
        })
    return bins


def main():
    receipt = read(PHOTO / "receipt.json")
    traces = read(OUT / "photo-traces.json")
    photos = []
    ids = set()
    for trace in traces:
        photo = next(row for row in receipt["photos"] if row["file"] == trace["file"])
        assert digest(PHOTO / photo["file"]) == photo["replay_image_sha256"]
        with Image.open(PHOTO / photo["file"]) as image:
            assert list(image.size) == photo["size_px"]
            assert not image.getexif().get(36867)  # DateTimeOriginal
            width, height = image.size
        for feature in trace["traces"]:
            assert all(0 <= x < width and 0 <= y < height for x, y in feature["pixels"])
        ids.update(photo["matches"][0]["features"])
        photos.append({**photo, **trace, "local_path": str(PHOTO / photo["file"]),
                       "capture_date_basis": "Original date absent from cached JPEG EXIF and source page."})

    native = runpy.run_path(str(ROOT / "area-reviews/15/inspect_native.py"))
    place = next(V2.glob("Roblox Studio/**/*.rbxlx"))
    host, _ = native["stream_native"](place, set())
    entries = [entry for entry in host["meshes"] if any(f"_{fid}_" in entry["node"] for fid in ids)]
    _, blobs = native["stream_native"](place, {entry["key"] for entry in entries})
    mesh_manifest = read(V2 / "Rebuilt/geometry/manifest.json")
    origin = mesh_manifest["assembled_origin_east_up_south_m"]
    assert host["metersPerStud"] == mesh_manifest["meters_per_stud"]
    inventory = read(OBS / "edges.json")
    edges = {key: {**inventory["features"][key], "plane_matches": [], "surveys": {}} for key in EDGE_IDS}
    payload = []
    for entry in entries:
        key = entry["key"]
        mesh = np.asarray(native["triangles"](entry, blobs[key], host["metersPerStud"], origin))
        payload.append({"key": key, "node": entry["node"], "faces": len(mesh), "sha256": sha256(blobs[key]).hexdigest()})
        for edge in edges.values():
            match = wall_faces(mesh, edge)
            if match:
                edge["plane_matches"].append({"key": key, "node": entry["node"], **match})
    for flight, metadata in inventory["flights"].items():
        archive = OBS / f"{flight}.npz"
        actual = digest(archive)
        assert actual == metadata["cropped_sha256"]
        with np.load(archive) as survey:
            for key, edge in edges.items():
                points = survey[key]
                edge["surveys"][flight] = {
                    **metadata, "path": str(archive), "point_count": len(points),
                    "low_facade_return_bins": survey_bins(points),
                }
    assert len(entries) == len(blobs) == 22
    assert all(edge["plane_matches"] for edge in edges.values())
    evidence = {
        "status": "evidence_only",
        "building": "Bauer Wurster Hall",
        "photos": photos,
        "native": {
            "place": str(place), "sha256": digest(place), "tile": "r03_c07",
            "assembled_origin_east_up_south_m": origin, "meters_per_stud": host["metersPerStud"],
            "tile_translation_in_assembled_m": next(
                tile["translation_in_assembled_m"] for tile in mesh_manifest["tiles"] if tile["id"] == "r03_c07"
            ),
            "node_meshes": payload,
        },
        "edge_frame": "plan = start + station * axis + offset * outward; position = [east, elevation, south]",
        "edges": edges,
        "placement": {
            "candidate_edge": "r6415953-e0014",
            "candidate_basis": "Long west envelope beside the tower and projecting wing; contains several different host mesh spans.",
            "alternative_edge": "r6415953-e0016",
            "registered_target_wall": None,
            "element_dimensions_m": None,
            "suppress_native_faces": [],
            "suppress_native_instances": [],
            "patch_mesh": None,
            "decision": "Retain the v2 geometry. The two photos confirm the entrance framing and exposed concrete piers, but the broad view obscures the door and the close view omits control lines that tie the frame to a surveyed station.",
            "survey_limit": "The 2021 low-band positive offsets on e0014 peak at stations 6–8 m (41 returns). The 2018 crop has zero corresponding positive-offset returns in that bin. The denser 2021 offsets on e0016 also lack consistent repeat support. Neither survey identifies pier edges or the door plane.",
            "unresolved": ["Door and pier station", "Frame metric width and height", "Pier footprint and portal recess depth", "Wall span to replace"]
        },
        "verification": {
            "photo_hashes_dimensions_and_trace_ranges": "passed for both photos",
            "native_mesh_blobs_decoded": len(blobs),
            "edge_plane_tolerance_m": .02,
            "survey_archive_hashes": "passed for both flights",
            "patch_checks": "No patch was emitted because metric registration was unresolved."
        },
    }
    (OUT / "review.json").write_text(json.dumps(evidence, indent=2) + "\n")
    for key, edge in edges.items():
        print(key, [(m["key"], len(m["face_indices"])) for m in edge["plane_matches"]],
              {name: row["point_count"] for name, row in edge["surveys"].items()})


if __name__ == "__main__":
    main()
