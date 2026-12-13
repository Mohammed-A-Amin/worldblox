"""Read back the frozen probe and record only supported observations."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from probe import BUILD, EDGES, HERE, META, ORIGIN, local, once

PHOTO_DIR = HERE.parents[1] / "accessibility-photos"
TRACES = {
    "da5a04eba41e532662.jpg": {
        "brow_visible_fascia_line": [[95, 322], [432, 239], [753, 161], [1011, 104]],
        "window_band_lower_edge": [[147, 363], [433, 310], [710, 255]],
        "entrance_front_opening_visible_edges": [[532, 511], [533, 345], [670, 325], [671, 378]],
        "entrance_recess_back_visible": [[573, 387], [663, 370]],
    },
    "57f8bc0600593f616e.jpg": {
        "rightmost_visible_wood_door_jamb": [[354, 0], [400, 556]],
        "stone_recess_inside_corner": [[655, 0], [670, 516]],
    },
    "8005a7684e6975e3ea.jpg": {
        "ramp_retaining_wall_visible_cap": [[687, 560], [877, 359], [1001, 274]],
        "west_wall_ramp_side_partial_base": [[0, 203], [242, 242]],
    },
}
FLIGHTS = ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")
HOST = "r01_c06_w24025051.0_0_0_0_building-wall-finish"

def round_array(values):
    return np.round(values, 3).tolist()

def vertical_hits(triangles, station, depth):
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    good = abs(det) > 1e-9
    delta = np.array([station, depth]) - a[good, :2]
    u = (delta[:, 0] * ac[good, 1] - delta[:, 1] * ac[good, 0]) / det[good]
    v = (ab[good, 0] * delta[:, 1] - ab[good, 1] * delta[:, 0]) / det[good]
    inside = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    z = a[good, 2] + u * ab[good, 2] + v * ac[good, 2]
    return round_array(np.unique(np.round(z[inside], 3)))

def main():
    receipt = json.loads((PHOTO_DIR / "receipt.json").read_text())
    rows = next(value for value in receipt.values() if isinstance(value, list) and value
                and isinstance(value[0], dict) and "file" in value[0])
    sources = []
    for row in rows:
        filename = row.get("file")
        if filename not in TRACES:
            continue
        path = PHOTO_DIR / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["replay_image_sha256"]
        image = Image.open(path)
        assert list(image.size) == row["size_px"] and not image.getexif()
        draw = ImageDraw.Draw(image)
        for points, color in zip(TRACES[filename].values(), ("#28fcca", "#ffcf42", "#ff76a8", "#65b6ff")):
            draw.line([tuple(point) for point in points], fill=color, width=3)
            for x, y in points:
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
        image.save(HERE / (Path(filename).stem + "-trace.png"))
        sources.append({**row, "capture_date": None, "pixel_traces_xy": TRACES[filename]})
    assert len(sources) == len(TRACES)
    native = json.loads((HERE / "native.json").read_text())
    surveys = {}
    for suffix in ("0005", "0006"):
        edge = EDGES["w24025051-e" + suffix]
        frame = np.load(HERE / (suffix + ".npz"))
        roof = frame[HOST.replace("wall-finish", "roof-finish")]
        skin = frame[HOST]
        probes = {}
        for flight in FLIGHTS:
            pts = frame[flight]
            rows = []
            for s in np.arange(2, edge["length_m"] - 3, 3):
                band = pts[(pts[:,0] >= s) & (pts[:,0] < s+3) & (pts[:,1] > -2.6)
                           & (pts[:,1] < 1) & (pts[:,2] >= 121.5) & (pts[:,2] < 122)
                           & (pts[:,3] == pts[:,4])]
                assert len(band) >= 5
                rows.append({"station_limits_m": [s,s+3], "n": len(band),
                             "depth_quantiles_p05_p50_p95_m": round_array(np.quantile(band[:,1],[.05,.5,.95])),
                             "height_quantiles_p05_p50_p95_m": round_array(np.quantile(band[:,2],[.05,.5,.95])),
                             "point_source_ids": sorted(set(band[:,5].astype(int).tolist()))})
            probes[flight] = {"ept_url": f"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{flight}/ept.json",
                              "total_cached_returns": len(pts), "candidate_brow_band": rows}
        wall_rows = []
        for station in np.arange(4, edge["length_m"], 6):
            wall = skin[(abs(skin[:,:,1]).max(1)<.005) & (skin[:,:,0].min(1)<station)
                        & (skin[:,:,0].max(1)>station)]
            wall_rows.append({"station_m": station, "coplanar_face_count": len(wall),
                              "coplanar_face_height_extents_m": round_array([wall[:,:,2].min(),wall[:,:,2].max()]),
                              "visual_roof_hits_at_depth_minus_1m": vertical_hits(roof, station, -1)})
        overlaps = []
        for placement in native["placements"]:
            x,y,z = np.array(placement["xyz"]) + ORIGIN
            s,d,h = local(np.array([[x,z,y]]),edge)[0]
            if 0 <= s <= edge["length_m"] and abs(d) < 0.5:
                overlaps.append({"id": placement["id"], "wall": placement["wall"], "kit": placement["kit"],
                                 "center_station_depth_height_m": round_array([s,d,h])})
        surveys[edge["id"]] = {"edge": edge, "native_wall_probes": wall_rows, "flights": probes,
                               "near_plane_legacy_placement_centers": overlaps}
    with once(BUILD).open("rb") as stream:
        place_sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            place_sha.update(chunk)
    out = {
        "status": "evidence_only_no_geometry",
        "scope": "Stanley Hall west main entrance and projecting upper brow",
        "native_place": str(once(BUILD)),
        "native_place_sha256": place_sha.hexdigest(),
        "native_host": HOST,
        "adjacent_feature": "w473598398 (no faces reach either probed west edge)",
        "native_nodes": native["nodes"],
        "native_frame": {"assembled_origin_east_up_south_m": ORIGIN.tolist(),
                         "meters_per_stud": META["meters_per_stud"],
                         "transform": "For E,S = edge.start + s*edge.axis + d*edge.outward and NAVD88 height h, native studs = ([E,h,S]-assembled_origin)/meters_per_stud. d>0 is exterior."},
        "sources": sources,
        "candidate_walls": surveys,
        "findings": [
            "The photos show a continuous projecting brow over a window band and a tall recessed main portal. The door close-up confirms a separate stone return and a glazed wood door. The ramp photo confirms the side approach but obscures the portal and brow.",
            "Both surveys show a persistent outer horizontal roof band near 121.7-121.9 m. The band is inside the mapped wall in both edge frames; its assignment as the brow top is plausible. The data do not resolve the lower edge, facade setback or full run endpoints.",
            "The actual decoded native wall has coplanar faces through the surveyed height band. A standalone slab at the observed depths would be inside that skin; an outward extension would lack measured support. Replacing the skin would require a registered setback and end tie. Neither west edge is uniquely established as the entrance station."
        ],
        "dimensions": {"candidate_top_band_m_navd88": [121.5,122.0], "depth_thickness_and_run": None,
                       "entrance_width_height_depth_and_station": None},
        "suppress_placement_ids": [],
        "replace_nodes": [],
        "add_nodes": [],
        "verification": "Decoded exact native host, hashed source photos and place, extracted both frozen survey flights, checked matched station bands and native coplanar wall/roof probes. Pixel traces are manual screen observations, not camera-calibrated coordinates.",
        "hidden_or_unresolved": ["Brow underside thickness and back join", "Brow run ends behind tree or outside image",
                                 "Entrance location along either registered frame and below-grade tie",
                                 "Portal sill and most door leaves behind stairs, planting, and deep shade"],
    }
    (HERE / "review.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Verified source images:", len(sources), "| Survey-supported frames:", len(surveys), "| Geometry edits: 0")

if __name__ == "__main__":
    main()
