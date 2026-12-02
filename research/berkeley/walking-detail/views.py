"""Choose walking-height comparison cameras from footpaths and outdoor stairs."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def select(source, candidate):
    m = json.loads((source / "manifest.json").read_text())
    region = Grid(m["bounds_wsen"])
    center = np.array(m["assembled_origin_east_up_south_m"])
    survey = prepare_survey(region, Path(".cache/worldblox"))
    buildings, scenery, _ = load_map(region, Path(".cache/osm"))
    obstacles = shapely.union_all([p for _, p, _ in buildings])
    details = json.loads((candidate / "detail.json").read_text())["features"]
    accepted = {r["id"] for r in details}
    routes = [
        f
        for f in scenery.features
        if f.kind == "road"
        and f.tags.get("highway") in ("footway", "pedestrian", "path")
    ]

    def xyz(point, height):
        x, z = point
        return ([x, float(survey.ground(x, z)) + height, z] - center).tolist()

    views = []
    for label in ("Latimer Hall", "Haviland Hall"):
        fid, poly, _ = next(
            b for b in buildings if b[2].get("name") == label and b[0] in accepted
        )
        options = []
        ring = np.asarray(shapely.orient_polygons(poly).exterior.coords)
        for a, b in itertools.pairwise(ring):
            mid = (a + b) / 2
            length = np.linalg.norm(b - a)
            if length < 9:
                continue
            axis = (b - a) / length
            normal = np.array([axis[1], -axis[0]])
            ideal = Point(mid + normal * 17 + axis * 6)
            for route in routes:
                if route.geometry.distance(ideal) > 9:
                    continue
                eye = np.array(
                    route.centerline.interpolate(
                        route.centerline.project(ideal)
                    ).coords[0]
                )
                if (eye - mid) @ normal < 9 or obstacles.intersects(
                    LineString([eye, mid + normal * 0.2])
                ):
                    continue
                options.append(
                    (
                        np.linalg.norm(eye - np.array(ideal.coords[0]))
                        - min(length, 30) * 0.1,
                        eye,
                        mid,
                    )
                )
        _, eye, target = min(options, key=lambda item: item[0])
        views.append(
            {"name": label, "id": fid, "eye": xyz(eye, 1.65), "target": xyz(target, 5)}
        )
    options = []
    for f in scenery.features:
        if (
            f.id not in accepted
            or f.kind != "steps"
            or not 6 <= f.centerline.length <= 18
        ):
            continue
        pts = np.array(f.centerline.coords)[[0, -1]]
        h = survey.ground(*pts.T)
        if h[0] > h[1]:
            pts = pts[::-1]
        direction = pts[1] - pts[0]
        direction /= np.linalg.norm(direction)
        ideal = Point(pts[0] - direction * 3)
        for route in routes:
            if route.geometry.distance(ideal) > 1.5:
                continue
            eye = np.array(
                route.centerline.interpolate(route.centerline.project(ideal)).coords[0]
            )
            mid = pts.mean(axis=0)
            if obstacles.intersects(LineString([eye, mid])):
                continue
            options.append(
                (
                    abs(abs(h[1] - h[0]) / f.centerline.length - 0.23)
                    + ideal.distance(Point(eye)),
                    f.id,
                    eye,
                    mid,
                )
            )
    _, fid, eye, target = min(options, key=lambda item: item[0])
    views.append(
        {
            "name": "Mapped campus stairs",
            "id": fid,
            "eye": xyz(eye, 1.65),
            "target": xyz(target, 0.65),
        }
    )
    write_json(candidate / "cameras.json", views)


if __name__ == "__main__":
    select(*map(Path, sys.argv[1:]))
