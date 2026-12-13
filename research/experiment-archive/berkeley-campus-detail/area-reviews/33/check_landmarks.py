"""Validate pixel picks, draw markers, and evaluate independent-view transfer."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
CONTROLS = ("north_upper_center", "south_upper_center",
            "north_middle_center", "south_middle_center")
COLORS = {
    "glazed_opening_polygons": "#3bff90",
    "door_polygons": "#ffee43",
    "trim_points": "#ff8859",
    "registration_points": "#66e8ff",
    "header_and_fixed_jamb_points": "#66e8ff",
}


def annotate(filename, record):
    with Image.open(OUT / filename) as source:
        assert list(source.size) == record["dimensions"], filename
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for group, features in record.items():
        if group == "dimensions":
            continue
        color = COLORS[group]
        for name, coordinates in features.items():
            points = [coordinates] if isinstance(coordinates[0], int) else coordinates
            points = [tuple(p) for p in points]
            assert all(0 <= x < image.width and 0 <= y < image.height for x, y in points)
            if len(points) > 1:
                closed = group.endswith("polygons") or name.endswith("balcony_rail")
                if name != "ionic_capital_centers":
                    draw.line(points + (points[:1] if closed else []), fill=color, width=2)
            for x, y in points:
                draw.ellipse((x-2, y-2, x+2, y+2), fill=color, outline="black")
    image.save(OUT / f"{Path(filename).stem}-landmarks.png")


def homography(controls, target):
    rows, rhs = [], []
    for (x, y), (u, v) in zip(controls, target):
        rows.extend(([x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]))
        rhs.extend((u, v))
    return np.append(np.linalg.solve(rows, rhs), 1).reshape(3, 3)


def main():
    records = json.loads((OUT / "landmarks.json").read_text())
    for filename, record in records.items():
        if isinstance(record, dict):
            annotate(filename, record)
    primary = records["sproul-odac.jpg"]["registration_points"]
    check = records["sproul-campus-map.jpg"]["registration_points"]
    matrix = homography([primary[name] for name in CONTROLS],
                        [check[name] for name in CONTROLS])
    probes = {}
    for name, (x, y) in primary.items():
        u, v, w = matrix @ [x, y, 1]
        predicted = np.array([u, v]) / w
        probes[name] = dict(role="fit" if name in CONTROLS else "holdout",
                            marked_px=check[name], projected_px=predicted.round(3).tolist(),
                            residual_px=round(float(np.linalg.norm(predicted-check[name])), 3))
    assert max(probes[name]["residual_px"] for name in CONTROLS) < .01
    native = json.loads((OUT / "native-readback.json").read_text())
    walls = {}
    for edge, triangles in native["walls"].items():
        points = [point for triangle in triangles for point in triangle]
        if points:
            walls[edge] = {
                "triangles": len(triangles),
                "station_range_m": [min(p[0] for p in points), max(p[0] for p in points)],
                "elevation_range_m": [min(p[1] for p in points), max(p[1] for p in points)],
                "max_abs_plane_offset_m": max(abs(p[2]) for p in points),
            }
    result = {"controls": CONTROLS, "source_to_check_homography": matrix.tolist(),
              "view_transfer_in_map_photo_pixels": probes, "packed_wall_summary": walls}
    (OUT / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, probe in probes.items():
        print(name, probe["role"], probe["residual_px"])


if __name__ == "__main__":
    main()
