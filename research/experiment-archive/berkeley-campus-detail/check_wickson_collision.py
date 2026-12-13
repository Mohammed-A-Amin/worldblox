import shutil
from pathlib import Path

import numpy as np
import shapely
from shapely import Point
import trimesh

from build_pilot import package
from grade_native_crossings import load_place, once, read, wickson_grades
from streetscape import tagged_sidewalks
from surveyed_crossings import prepare_crossings
from worldblox.export import add_local, scenery_groups
from worldblox.grid import Grid
from worldblox.mapdata import build_scenery, load_map
from worldblox.survey import prepare_survey
from worldblox.terrain import ground_grid, terrain_mesh

root = Path("build/berkeley-campus-detail")
site = root / "wickson-collision-probe"
candidate_geometry = root / "complete/Rebuilt/geometry"
source_manifest = read(candidate_geometry / "manifest.json")
origin = np.asarray(source_manifest["assembled_origin_east_up_south_m"])
grid = Grid(source_manifest["bounds_wsen"])
cache = Path(".cache")
features, raw, _ = load_map(grid, cache/"osm", building_passages=True)
scenery, _ = tagged_sidewalks(raw, features)
scenery.low_relief_paving = True
scenery, fitted = prepare_crossings(scenery, Path('build'))
survey = prepare_survey(grid,cache/"worldblox",source="alameda",imagery=False)
subset = trimesh.Scene()
point = Point(read(Path("build/wickson-road-survey/frame.json"))["center"])
for tile in grid.tiles():
    if not tile.polygon.intersects(point.buffer(20)):
        continue
    heights = np.load(candidate_geometry/"terrain"/(tile.key+".npy"))
    off = np.array([tile.bounds[0],origin[1],tile.bounds[1]])
    local = trimesh.Scene()
    x, z, _ = ground_grid(tile.bounds, survey)
    ground, _ = terrain_mesh(tile, survey, post_grid=(x, z, heights))
    add_local(local,subset,ground,tile.key+"_ground",off,origin)
    for i,(kind,surface) in enumerate(scenery_groups(build_scenery(scenery,tile.polygon,survey,heights))):
        add_local(local,subset,surface,f"{tile.key}_{kind}_{i}",off,origin)
package(subset,"Wickson timber collision probe",site/"Roblox Studio",{},[],[{"eye":[0,60,0],"target":[1,2,3]}],"wickson-check")
geometry = site/"Rebuilt/geometry"
geometry.mkdir(parents=True,exist_ok=True)
shutil.copyfile(candidate_geometry/"manifest.json", geometry/"manifest.json")
packed=load_place(once(site))
timber=[m for m in packed[0]["meshes"] if "_wood-deck_" in m["node"]]
ordinary=[m for m in packed[0]["meshes"] if "_wood_" in m["node"]]
assert timber and ordinary and all(m["walkable"] for m in timber) and not any(m["walkable"] for m in ordinary)
print("Native collision classification",len(timber),len(ordinary),flush=True)
graded=wickson_grades(site,packed,raw,fitted["decks"])
for fid,result in graded.items():
    print(fid,result,flush=True)
    assert all(lane["max_step_m"] < .15 for lane in result["lanes"])
