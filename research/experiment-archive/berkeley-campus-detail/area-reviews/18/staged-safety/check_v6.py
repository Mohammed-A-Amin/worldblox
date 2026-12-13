from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA))
from grade_aprons import height, source_triangles, stream_positions

ROOT = Path('build/berkeley-campus-detail')
native = next((ROOT / "ground-photo-campus-v6-verified").glob("Roblox Studio/**/*.rbxlx"))
meta = json.loads(native.with_name("conversion.json").read_text())
surfaces = {"asphalt", "ground", "concrete", "pavers", "gravel", "grass", "survey", "sidewalk", "path"}
rows = {part["key"]: part for part in meta["meshes"]
        if (part["node"].startswith(("r04_c03_", "r04_c04_"))
        and part["node"].split("_")[2] in surfaces)
        or "w24025426" in part["node"]}
decoded = stream_positions(native, rows, meta["metersPerStud"])
terrain = np.concatenate([v for key,v in decoded.items() if "w24025426" not in key])
host = np.concatenate([v for key,v in decoded.items() if "w24025426" in key])
portions = defaultdict(list)
for asset in sorted(AREA.glob("w1363267897-*.glb")):
    portions[int(asset.stem.split("-")[1])].append(source_triangles(asset))
summary = []
for part,pieces in sorted(portions.items()):
    triangles = np.concatenate(pieces)
    lo,hi = triangles.min(axis=(0,1)),triangles.max(axis=(0,1))
    east,south = np.meshgrid(np.arange(lo[0]+.125,hi[0],.25),np.arange(lo[2]+.125,hi[2],.25))
    points = np.c_[east.ravel(),south.ravel()]
    floor = height(triangles,points)
    points,floor = points[np.isfinite(floor)],floor[np.isfinite(floor)]
    existing = height(terrain,points)
    host_top = height(host,points)
    polygon = unary_union([Polygon(t[:,[0,2]]) for t in triangles]).buffer(1e-5)
    edges = []
    for rings in ([polygon.exterior] if polygon.geom_type=="Polygon" else [p.exterior for p in polygon.geoms]):
        boundary = rings
        for station in np.arange(.25, boundary.length, .25):
            pt = boundary.interpolate(station)
            for angle in np.linspace(0,2*np.pi,16,endpoint=False):
                outward = np.array([np.cos(angle),np.sin(angle)])*.2
                outer = np.array([pt.x,pt.y])+outward
                inner = np.array([pt.x,pt.y])-outward
                if not polygon.covers(Point(outer)) and polygon.covers(Point(inner)):
                    edges.append((inner,outer))
    edges=np.array(edges)
    new_in=height(triangles,edges[:,0])
    old_out=height(terrain,edges[:,1])
    edge_drop=new_in-old_out
    rs=dict(approach=part, floor_probes=len(points),
            native_terrain_under_all=bool(np.isfinite(existing).all()),
            center_delta_m=np.percentile(floor-existing,[0,10,50,90,100]).tolist(),
            host_roof_overhead_probes=int((host_top>floor+2.1).sum()),
            seam_probe_count=len(edges),
            seam_drop_above_025_probes=int((edge_drop>.25).sum()),
            seam_drop_above_1m_probes=int((edge_drop>1.0).sum()),
            seam_drop_m=np.percentile(edge_drop[np.isfinite(edge_drop)],[0,10,50,90,100]).tolist())
    summary.append(rs)
result={"native_sha256": hashlib.file_digest(native.open("rb"),"sha256").hexdigest(),
        "host_nodes":[key for key in decoded if "w24025426" in key],
        "checks":summary}
(HERE/"v6-apron-safety.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
