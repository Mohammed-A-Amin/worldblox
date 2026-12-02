"""Intersect exported asphalt faces with each held-out pedestrian crossing."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, Point

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

folder = Path(__file__).parent

before = Path("build/berkeley-pillar-hydrants")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--local-curbs", action="store_true")
parser.add_argument("--all-local", action="store_true")
args = parser.parse_args()
local = args.local_curbs or args.all_local
scores = json.loads((folder / "curb-widths-berkeley.json").read_bytes())["pairs" if args.all_local else "scored"]
after = Path("build/berkeley-curb-width-local" if local else "build/berkeley-curb-width-transfer")
if args.all_local:
    after = Path("build/berkeley-curb-width-all")
grid = Grid(json.loads((before / "manifest.json").read_bytes())["bounds_wsen"])
features = {f.id:f for f in load_map(grid, Path(".cache/osm"))[1].features}
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
rows = {r["crossing"]: {} for r in scores}
for label, path in (("before",before),("after",after)):
    manifest = json.loads((path/"manifest.json").read_bytes())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scene = trimesh.load(path/"campus.glb", process=False)
    triangles = []
    for n in scene.graph.nodes_geometry:
        if "_asphalt_" not in n:
            continue
        t,k = scene.graph[n]
        mesh = scene.geometry[k].copy()
        mesh.apply_transform(t)
        tri = mesh.triangles[mesh.face_normals[:,1] > .1] + origin
        triangles.extend(shapely.polygons(tri[:,:,[0,2]]))
    index = shapely.STRtree(triangles)
    for r in scores:
        f = features[r["crossing"]]
        crossing = f.centerline
        road = features[r["road"]]
        p = crossing.intersection(road.centerline)
        line = LineString([road.centerline.interpolate(max(0,r["station_m"]-0.1)),road.centerline.interpolate(min(road.centerline.length,r["station_m"]+0.1))])
        tangent = np.diff(np.array(line.coords),axis=0)[0]
        normal = np.array([-tangent[1],tangent[0]])/line.length
        xy = np.array(p.coords[0])
        transect = LineString([xy - normal*25,xy + normal*25])
        asphalt = shapely.union_all([triangles[i] for i in index.query(transect,predicate="intersects")])
        segment = asphalt.intersection(transect)
        pieces = list(shapely.get_parts(segment))
        widths = []
        for piece in pieces:
            if piece.geom_type == "LineString" and piece.distance(p) < 0.001:
                widths = sorted([Point(piece.coords[i]).distance(p) for i in [0,-1]])
                break
        rows[f.id][label] = widths
        rows[f.id]["mapped_offsets_sorted_m"] = sorted(r["offsets_m"])
        if label=="after" and r["crossing"] == "w1087818837":
            eye = xy + normal*12 - tangent*4
            cam = dict(name=f.id,eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-origin).tolist(),
                       target=([xy[0],float(survey.ground(*xy))+.35,xy[1]]-origin).tolist())
            (after/"cameras.json").write_text(json.dumps([cam]))
(folder/("curb-width-all-meshes.json" if args.all_local else "curb-width-local-meshes.json" if local else "curb-width-meshes.json")).write_text(json.dumps(rows,indent=2)+"\n")
print(rows)
