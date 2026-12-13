"""Read the frozen V20 Stanley Hall payload and replay the cached aerial controls."""
import base64
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DETAIL = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "58"))
from probe import local
from review import round_array, vertical_hits

from audit_native_walls import streamed_values
from benchmark_native import geometry_columns, once
from worldblox.grid import Grid

BUILD = DETAIL / "ground-photo-campus-v20-verified"
META = json.loads((BUILD / "Rebuilt/geometry/manifest.json").read_text())
ORIGIN = np.array(META["assembled_origin_east_up_south_m"])
SCALE = META["meters_per_stud"]
FEATURES = {"w24025051", "w24025051.0", "w473598398"}
EXPECTED = "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"

def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def main():
    place = once(BUILD)
    assert sha256(place) == EXPECTED
    prior = json.loads((HERE.parent / "58/review.json").read_text())
    assert np.array_equal(ORIGIN, prior["native_frame"]["assembled_origin_east_up_south_m"])
    assert SCALE == prior["native_frame"]["meters_per_stud"]
    for photo in prior["sources"]:
        assert sha256(DETAIL / "accessibility-photos" / photo["file"]) == photo["replay_image_sha256"]

    nodes = {}
    placements = []
    for (kind, *_), raw in streamed_values(place, {"manifest", "LocalFacadePlacements", "FacadeBatches"}):
        data = json.loads(raw)
        if kind == "manifest":
            assert data["metersPerStud"] == SCALE
            nodes = {m["key"]: m for m in data["meshes"] if any(f in m["node"] for f in FEATURES)}
        else:
            entries = data["modules"] if kind == "LocalFacadePlacements" else data
            placements.extend(p for p in entries if p["feature"] in FEATURES)
    assert nodes
    packets = defaultdict(list)
    for (_, key, chunk), raw in streamed_values(place, {"Geometry"}, keys=nodes):
        packets[key].append((chunk, raw))
    geometry = defaultdict(list)
    readback = []
    for key, mesh in nodes.items():
        blob = base64.b64decode("".join(raw for _, raw in sorted(packets[key])), validate=True)
        points = (geometry_columns(mesh, blob)[0] + mesh["center"]) * SCALE + ORIGIN
        assert len(points) == mesh["faces"] and np.isfinite(points).all()
        geometry[mesh["node"]].append(points[:, :, [0, 2, 1]])
        readback.append({"node": mesh["node"], "key": key, "triangles": len(points),
                         "min_east_up_south_m": points.min(axis=(0, 1)).tolist(),
                         "max_east_up_south_m": points.max(axis=(0, 1)).tolist()})
    geometry = {node: np.concatenate(chunks) for node, chunks in geometry.items()}

    entrances = {}
    grid = Grid(META["bounds_wsen"])
    for file in sorted(HERE.glob("osm-*.json")):
        for element in json.loads(file.read_text())["elements"]:
            if element.get("tags", {}).get("entrance"):
                entrances[element["id"]] = element
    main_entrance = next(e for e in entrances.values() if e["tags"]["entrance"] == "main")
    east, south = grid.project(main_entrance["lon"], main_entrance["lat"])
    results = {}
    host = prior["native_host"]
    for edge_id, previous in prior["candidate_walls"].items():
        edge = previous["edge"]
        station, depth, _ = local(np.array([[east, south, 0]]), edge)[0]
        skin = local(geometry[host].reshape(-1, 3), edge).reshape(-1, 3, 3)
        roof = local(geometry[host.replace("wall-finish", "roof-finish")].reshape(-1, 3), edge).reshape(-1, 3, 3)
        wall_rows = []
        stations = [r["station_m"] for r in previous["native_wall_probes"]]
        if -0.05 <= station <= edge["length_m"] + 0.05 and abs(depth) < 0.05:
            stations.append(float(np.clip(station, 0.10, edge["length_m"] - 0.10)))
        for sample in stations:
            wall = skin[(abs(skin[:, :, 1]).max(1) < .005) &
                        (skin[:, :, 0].min(1) < sample) & (skin[:, :, 0].max(1) > sample)]
            wall_rows.append({
                "station_m": sample,
                "coplanar_face_count": len(wall),
                "wall_triangle_height_ranges_m": round_array(np.column_stack((wall[:, :, 2].min(1), wall[:, :, 2].max(1)))),
                "roof_hits_at_depth_minus_1m": vertical_hits(roof, sample, -1),
            })
        results[edge_id] = {
            "length_m": edge["length_m"], "main_entrance_station_m": station,
            "main_entrance_outward_depth_m": depth, "wall_probes": wall_rows,
            "survey_brow_bands": previous["flights"],
        }
    matches = [edge_id for edge_id, row in results.items()
               if -0.05 <= row["main_entrance_station_m"] <= row["length_m"] + 0.05
               and abs(row["main_entrance_outward_depth_m"]) < .05]
    assert matches == ["w24025051-e0005", "w24025051-e0006"]
    assert sha256(place) == EXPECTED
    output = {
        "baseline": str(place.resolve()), "sha256": EXPECTED,
        "frame": {k: META[k] for k in ("bounds_wsen", "meters_per_stud", "assembled_origin_east_up_south_m")},
        "native_nodes": readback, "facade_placement_count": len(placements),
        "placement_ids": [p["id"] for p in placements],
        "source_photos": prior["sources"],
        "osm_entrances": list(entrances.values()),
        "main_entrance_east_south_m": [east, south], "main_entrance_edges": matches,
        "candidate_edges": results,
    }
    (HERE / "readback.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"{len(readback)} native mesh chunks, {len(placements)} placements, {len(prior['sources'])} photo hashes")
    print(f"Main entrance matched the shared endpoint of {matches}")

if __name__ == "__main__":
    main()
