"""Read both exported walking surfaces against matching 2018 path ground returns."""
import json
from pathlib import Path
import sys
import re
import numpy as np
import shapely
import trimesh
from shapely.ops import substring
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def grade(before,after,screen_before):
    m=json.loads((after/"manifest.json").read_bytes()); g=Grid(m["bounds_wsen"])
    _,s,_=load_map(g,Path(".cache/osm"));fs={f.id:f for f in s.features}
    screens=[json.loads(p.read_bytes()) for p in (screen_before,after/"screen.json")]
    lookup=[{(r["stair"],r["path"]):r for r in rs} for rs in screens]
    scenes=[trimesh.load_scene(p/"campus.glb",process=False) for p in (before,after)]
    origin=np.asarray(m["assembled_origin_east_up_south_m"])
    records=json.loads((after/"sources.json").read_bytes())["surveyed_stair_approaches"]
    out=[]
    for record in records:
        key=(record["stair"],record["path"])
        original=lookup[0][key];f=fs[key[1]];line=f.centerline if original["path_end"]==0 else f.centerline.reverse()
        region=substring(line,0,min(2.5,line.length)).buffer(min(.60,.35*f.geometry.area/line.length),cap_style="flat")
        tiles=[t.key for t in g.tiles() if t.polygon.intersects(region)]
        data=dict(stair=key[0],path=key[1],join_deltas_m=[d[key]["join_deltas_m"] for d in lookup])
        for year,flight in [("primary","CA_AlamedaCo_3_2021"),("older","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
            pts=extract(g,region,flight,classes=(2,))
            scores=[]
            for scene in scenes:
                nodes=[n for n in scene.graph.nodes_geometry if n[:7] in tiles and re.search(r"_(ground|(pavers|asphalt|wood|gravel|concrete|brick|stone)_\d+)$",n)]
                surface=mesh_heights(_world_mesh(scene,nodes,origin),pts[:,:2])
                diff=abs(surface-pts[:,2])
                scores.append(dict(points=len(diff),mae_m=float(diff.mean()),within15cm=int((diff<.15).sum())))
            data[year]=scores
        out.append(data)
    return out


if __name__=="__main__":
    print(json.dumps(grade(*map(Path, sys.argv[1:])),indent=2))
