"""Pick a camera on the largest proposed height change before inspecting height labels."""
import json
from pathlib import Path
import numpy as np
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.export import write_json

p=Path("build/oakland-roof-height-half")
manifest=json.loads((p/"manifest.json").read_text())
matches=json.loads((p/"sources.json").read_text())["map"]["height_fusion"]["matches"]
fid=max(matches,key=lambda f:abs(matches[f]["peak_m"]-matches[f]["nominal_peak_m"]))
g=Grid(manifest["bounds_wsen"])
survey=prepare_survey(g,Path(".cache/worldblox"),source="global")
poly=next(poly for i,poly,_ in load_map(g,Path(".cache/osm"))[0] if i==fid)
cx,cz=poly.centroid.coords[0]
size=poly.area**.5
ground=float(survey.ground(np.array([cx]),np.array([cz]))[0])
target=np.array([cx,ground+matches[fid]["peak_m"]*.6,cz])-manifest["assembled_origin_east_up_south_m"]
eye=target+[size*1.5,size*.7,size*1.3]
write_json(p/"cameras.json",[dict(name=fid,eye=eye.tolist(),target=target.tolist())])
print(fid)
