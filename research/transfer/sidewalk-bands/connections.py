"""Check whether polygon components of proposed sidewalks touch existing mapped pedestrian routes."""
from pathlib import Path
import json
import numpy as np
import shapely
from shapely.ops import unary_union

from calibrate import sample_grid
from local import anchors, descriptor, predict, FALLBACK
from trial import additions
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

root=Path("build/berkeley-sidewalk-gaplocal")
origin=np.asarray(json.loads((root/"manifest.json").read_bytes())["assembled_origin_east_up_south_m"])
grid=Grid(json.loads((root/"manifest.json").read_bytes())["bounds_wsen"])
buildings,scene,_=load_map(grid,Path(".cache/osm"))
routes={f.id:f for f in scene.features}
walks=unary_union([f.geometry for f in scene.features if f.kind=="road" and f.tags.get("highway") in ("pedestrian","footway","path")
                  and f.tags.get("layer","0")==f.tags.get("level","0")=="0"])
donors=anchors(scene.features,sample_grid(grid,scene))
summary={}
for label,gap in (("road_edge",0),("fixed",FALLBACK),("local","local")):
    made=additions(grid,buildings,scene,gap)
    joined=unary_union([r[2] for r in made])
    components=[p for p in shapely.get_parts(joined) if p.area>=1]
    far=[p for p in components if p.distance(walks)>.1]
    summary[label]=dict(sides=len(made),components=len(components),area_m2=sum(p.area for p in components),
                        isolated_components=len(far),isolated_area_m2=sum(p.area for p in far))
    if label!="local":continue
    adjusted=[]
    for fid,side,poly,mat,width in made:
        d=descriptor(routes[fid],side)
        offset,n=predict(d,donors,"street")
        if n and abs(offset-FALLBACK)>.1:adjusted.append((abs(offset-FALLBACK),fid,side,offset,poly))
    summary[label]["sides_changed_over_10cm"]=len(adjusted)
    if adjusted:
        _,fid,side,offset,p=max(adjusted,key=lambda r:r[0])
        line=routes[fid].centerline;target=np.array(p.representative_point().coords[0]);pos=line.project(p.representative_point())
        eye=np.array(line.interpolate(pos+9 if pos+9<line.length else max(0,pos-9)).coords[0])
        survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
        cam=dict(name=fid+"-"+side,eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-origin).tolist(),
                 target=([target[0],float(survey.ground(*target))+.3,target[1]]-origin).tolist())
        (root/"cameras.json").write_text(json.dumps([cam]))
        summary[label]["camera"]=dict(way=fid,side=side,gap_m=offset)
Path(__file__).with_name("local-connections.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary)
