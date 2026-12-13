from pathlib import Path
import json
import laspy
import numpy as np
from pyproj import Transformer

SITE = Path("build/berkeley-campus-detail")
BASE = SITE / "ground-photo-campus-v14-verified"
LAZ = Path("build/roofer-campus-raw-serial/w24025027/unaltered.laz")
FEATURE = "w24025027"

def survey_points():
    manifest = json.loads((BASE / "Rebuilt/geometry/manifest.json").read_text())
    west, south, east, north = manifest["bounds_wsen"]
    survey = laspy.read(LAZ)
    lon, lat = Transformer.from_crs(32610, 4326, always_xy=True).transform(survey.x, survey.y)
    x = (lon - west) * manifest["width_m"] / (east - west)
    z = (north - lat) * manifest["height_m"] / (north - south)
    return np.column_stack((x, survey.z, z)), np.asarray(survey.classification)

def wall_frames():
    edges = json.loads(Path("build/wall-observability/edges.json").read_text())["features"]
    return {key: row for key, row in edges.items() if row["feature"] == FEATURE}

if __name__ == "__main__":
    points, classification = survey_points()
    for key, edge in wall_frames().items():
        if key[-1] not in "23":
            continue
        horizontal = points[:, [0, 2]] - edge["start"]
        stations, depths = horizontal @ edge["axis"], horizontal @ edge["outward"]
        for lo, hi in ((0, 8), (8, 16), (16, 24), (24, 30)):
            for a, b in ((-4,-3),(-3,-2),(-2,-1),(-1,-.3),(-.3,.3),(.3,1),(1,2)):
                z = points[(stations>=lo)&(stations<hi)&(depths>=a)&(depths<b),1]
                counts, borders = np.histogram(z, np.arange(78,96,.2))
                peaks = [(round(borders[i]+.1,1),counts[i]) for i in counts.argsort()[-5:][::-1] if counts[i]]
                print(key[-1],lo,hi,a,b,peaks)
