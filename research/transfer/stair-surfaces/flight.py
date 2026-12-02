"""Compare a campus stair's exported surface with two flights, one tread at a time."""
import json
import sys
import re
from pathlib import Path

import numpy as np
import shapely
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _stair_count, load_map
sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def evaluate(package, ids):
    m = json.loads((package/"manifest.json").read_bytes())
    grid = Grid(m["bounds_wsen"])
    _, scenery, _ = load_map(grid,Path(".cache/osm"))
    scene = trimesh.load_scene(package/"campus.glb",process=False)
    origin = np.asarray(m["assembled_origin_east_up_south_m"])
    out = []
    for f in scenery.features:
        if f.id not in ids or f.kind != "steps":
            continue
        line = f.centerline
        width = f.geometry.area/line.length
        corridor = line.buffer(width*.35,cap_style="flat")
        tiles = [t.key for t in grid.tiles() if t.polygon.intersects(corridor)]
        nodes = [n for n in scene.graph.nodes_geometry if n[:7] in tiles and
                 re.search(r"_(ground|(pavers|asphalt|wood|gravel|concrete|brick|stone)_\d+)$",n)]
        floor = _world_mesh(scene,nodes,origin)
        n = _stair_count(f)
        flights = []
        for flight in ("CA_AlamedaCo_3_2021","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
            pts = extract(grid,corridor,flight,classes=(2,))
            if not len(pts):
                flights.append([])
                continue
            z = mesh_heights(floor,pts[:,:2])
            station = shapely.line_locate_point(line,shapely.points(pts[:,:2]),normalized=True)*n
            flights.append([[round(float(k),4), round(float(h),4),round(float(p),4)]
                            for k,h,p in zip(station,pts[:,2],z) if np.isfinite(p)])
        out.append(dict(feature=f.id,tags=f.tags,count=n,length_m=line.length,
                        width_m=width,primary=flights[0],older=flights[1]))
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1]),set(sys.argv[2:])),indent=1))
