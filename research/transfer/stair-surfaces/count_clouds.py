"""Collect ground returns along stairways without using a step count or tread layout."""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from worldblox.grid import Grid
from worldblox.mapdata import load_map
sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def collect(package, selected, flight):
    manifest = json.loads((package/"manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"])
    _,scene,src = load_map(grid,Path(".cache/osm"))
    assert src["responses_sha256"] == json.loads((package/"sources.json").read_bytes())["map"]["responses_sha256"]
    records = []
    for f in scene.features:
        if f.kind != "steps" or f.id not in selected:
            continue
        line = f.centerline
        width = f.geometry.area/line.length
        corridor = line.buffer(width*.35,cap_style="flat")
        pts = extract(grid,corridor,flight,classes=(2,))
        stations = shapely.line_locate_point(line,shapely.points(pts[:,:2]))
        records.append(dict(feature=f.id,length_m=line.length,
                            samples=np.column_stack((stations,pts[:,2])).round(5).tolist()))
    return records


if __name__ == "__main__":
    root = Path(__file__).parent
    sites = [r["feature"] for r in json.loads((root/"campus.json").read_bytes()) if r["mapped_count"]]
    older = "--older" in sys.argv
    flight = "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018" if older else "CA_AlamedaCo_3_2021"
    print(json.dumps(collect(Path(sys.argv[1]),set(sites+sys.argv[2:]),flight)))
