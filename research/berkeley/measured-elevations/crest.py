"""Compare raw airborne crest strips with the long mapped stage alignment in each acquisition."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString
from stage import HERE, physical_frame

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.survey import PRIMARY, REFERENCE


def check(folder):
    path = HERE.parent / "automatic-openings" / "flight_support.py"
    spec = importlib.util.spec_from_file_location("flight_support", path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    grid = Grid()
    c, u, v, *_ = physical_frame(grid)
    strip = LineString([c - 17 * u, c + 17 * u])
    report = json.loads((folder / "greek-stage-registered.json").read_bytes())
    h = report["asset"]["wall_to_cornice_m"]
    out = {}
    for key, source in [("primary", PRIMARY), ("earlier", REFERENCE)]:
        points, count = reader.load_points(grid, strip, source)
        station = (points[:, :2] - c) @ u
        across = (points[:, :2] - c) @ v
        rows = []
        for mark in report["airborne_crest_checks"][key]["observations"]:
            choose = (
                (abs(station - mark["station"]) < 0.5)
                & (abs(across) < 4)
                & (abs(points[:, 2] - mark["deck"] - h) <= 1)
            )
            a = across[choose]
            if len(a) >= 3:
                rows.append(
                    {
                        "station": mark["station"],
                        "return_count": len(a),
                        "q10_q50_q90_across_m": np.quantile(
                            a, [0.1, 0.5, 0.9]
                        ).tolist(),
                    }
                )
        q = np.array([r["q10_q50_q90_across_m"] for r in rows])
        out[key] = {
            "raw_non_ground_source": source,
            "LAS_files": count,
            "observed_stations": len(rows),
            "points_in_eligible_stations": sum(r["return_count"] for r in rows),
            "median_station_q10_q50_q90_across_m": np.median(q, axis=0).tolist()
            if len(q)
            else [],
            "stations": rows,
        }
    return {
        "definition": "Signed offset from mapped stage line, positive toward audience. Non-ground returns within ±1 m of the drawing-predicted roof elevation and within ±4 m horizontally, minimum three points per 1 m station. Crest localization cannot independently localize a specific vertical wall face or door.",
        "flights": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    write_json(folder / "raw-crest.json", check(folder))
