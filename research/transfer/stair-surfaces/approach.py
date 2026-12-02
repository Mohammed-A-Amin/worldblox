"""Measure the upper stair-to-path join on its mapped course and both survey flights."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def run(base, stair_id, path_id):
    manifest=json.loads((base/"manifest.json").read_bytes())
    grid=Grid(manifest["bounds_wsen"])
    _,sc,_=load_map(grid,Path(".cache/osm"))
    features={f.id:f for f in sc.features}
    stair,path=[features[k].centerline for k in (stair_id,path_id)]
    assert stair.coords[-1]==path.coords[0]
    line=LineString([*stair.coords,*list(path.coords)[1:]])
    distance=np.arange(-4, min(20,path.length), .1)
    def points(ds):
        return shapely.get_coordinates(shapely.line_interpolate_point(line,stair.length+ds))
    axis=points(distance+.02)-points(distance-.02)
    across=axis[:,::-1]*[-1,1]/np.linalg.norm(axis,axis=1)[:,None]
    samples=np.concatenate([points(distance)+k*across for k in (-.4,0,.4)])
    tiles=[t.key for t in grid.tiles() if t.polygon.intersects(line.buffer(1))]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    origin=np.array(manifest["assembled_origin_east_up_south_m"])
    nodes=[n for n in scene.graph.nodes_geometry if n[:7] in tiles and re.search(r"_(ground|(concrete|pavers|brick|asphalt|wood|gravel|stone)_\d+)$",n)]
    floor=_world_mesh(scene,nodes,origin)
    ground=_world_mesh(scene,[n for n in nodes if n.endswith("_ground")],origin)
    h=mesh_heights(floor,samples).reshape(3,-1)
    corridor=path.buffer(.60,cap_style="flat").intersection(grid.polygon)
    out=dict(distance_m=distance.tolist(),lanes_m=h.tolist(),
             bare_ground_m=mesh_heights(ground,points(distance)).tolist(),flights={})
    for year,name in [("primary","CA_AlamedaCo_3_2021"),("older","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
        pts=extract(grid,corridor,name,classes=(2,))
        ds=shapely.line_locate_point(path,shapely.points(pts[:,:2]))
        pts=pts[ds<20]; ds=ds[ds<20]
        surf=mesh_heights(floor,pts[:,:2])
        out["flights"][year]=np.column_stack((ds,pts[:,:3],surf)).round(5).tolist()
    return out


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),*sys.argv[2:]),indent=1))
