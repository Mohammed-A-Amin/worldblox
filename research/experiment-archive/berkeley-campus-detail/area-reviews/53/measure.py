"""Extract the two frozen surveys in a frame centered on the south wall."""
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
from shapely import Polygon

from audit_native_walls import read_manifest, streamed_values
from benchmark_native import once
from returns_fit import extract
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "ground-photo-campus"
FEATURE = "w24025437"
FLIGHTS = ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")
source = read_manifest(BUILD)
origin = np.array(source["assembled_origin_east_up_south_m"])
grid = Grid(source["bounds_wsen"])
footprint = json.loads(Path(f"build/roofer-campus-full-density/{FEATURE}/footprint.geojson").read_bytes())
ring = np.array(footprint["features"][0]["geometry"]["coordinates"][0])
lon, lat = Transformer.from_crs(32610,4326,always_xy=True).transform(*ring.T)
xy = np.column_stack(grid.project(lon,lat))
start, end = xy[[5,7]]
axis = (end-start) / np.linalg.norm(end-start)
out = np.array([axis[1],-axis[0]])
if out[1] < 0:
    out *= -1

def local(points):
    return np.column_stack(((points[:, :2]-start)@axis,(points[:, :2]-start)@out,points[:,2]))

def main():
    print("start/end",start,end,"out",out,"origin", origin)
    site = Polygon([start-axis*3-out*3,end+axis*3-out*3,end+axis*3+out*9,start-axis*3+out*9])
    for flight in FLIGHTS:
        raw = extract(grid,site,flight,classes=tuple(range(32)),point_source_ids=True,intensity=True)
        print(flight, len(raw), np.unique(raw[:,5], return_counts=True))
        np.savez_compressed(HERE / f"{flight}.npz",points=np.column_stack((local(raw),raw[:,3:])))
    for key,value in streamed_values(once(BUILD),{"manifest","FacadeBatches","LocalFacadePlacements"}):
        if key==("manifest",):
            meta=json.loads(value)
            print(meta["metersPerStud"],[m["node"] for m in meta["meshes"] if FEATURE in m["node"]])
        else:
            rows=json.loads(value)
            rows=rows["modules"] if isinstance(rows,dict) else rows
            matching=[r for r in rows if r["feature"]==FEATURE]
            if matching:
                print("placements",len(matching),matching[0])

if __name__ == "__main__":
    main()
