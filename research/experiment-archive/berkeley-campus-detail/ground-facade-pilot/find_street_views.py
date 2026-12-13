from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from shapely import LineString, Point, STRtree

from campus_references import store, street
from worldblox.grid import Grid
from worldblox.mapdata import load_map


ROOT=Path("build/berkeley-campus-detail")
OUT=ROOT/"kartaview-ground-pilot"
OUT.mkdir(exist_ok=True)
coverage=json.loads((ROOT/"ground-photo-coverage.json").read_bytes())["buildings"]
catalogue=json.loads((ROOT/"campus-photo-catalogue-expanded.json").read_bytes())
grid=Grid(catalogue["bounds_wsen"])
features,_,_=load_map(grid,Path(".cache/osm"),building_passages=True)
polygons={id:poly for id,poly,_ in features if id in coverage}
keys=list(polygons)
shapes=[polygons[id] for id in keys]
scene=STRtree(shapes)
cameras=catalogue["kartaview"]["images"]
coords={id:np.asarray(grid.project(float(c["lng"]),float(c["lat"]))) for id,c in cameras.items()}
sequences=defaultdict(list)
for id,cam in cameras.items():
    sequences[cam["sequenceId"]].append((int(cam["sequenceIndex"]),id))

upward=np.array([0,-1.])
sequence_heading={}
for sequence in sequences.values():
    sequence.sort()
    for k,(i,id) in enumerate(sequence):
        before,after=sequence[max(0,k-2)],sequence[min(len(sequence)-1,k+2)]
        direction=coords[after[1]]-coords[before[1]]
        length=np.linalg.norm(direction)
        if 5 <= length <= 44 and after[0]-before[0] <= 9:
            sequence_heading[id]=direction/length

targets=defaultdict(list)
for feature, record in catalogue["buildings"].items():
    if feature not in polygons or coverage[feature]["photos"]:
        continue
    footprint=polygons[feature]
    for item in record["kartaview_within_30m"]:
        id=item["id"]
        camera=cameras[id]
        eye=coords[id]
        yaw=float(camera["heading"])
        if camera["heading"]=="0":
            look=sequence_heading.get(id)
        else:
            angle=np.deg2rad(yaw)
            look=np.array([np.sin(angle),-np.cos(angle)])
        if look is None or float(camera["gpsAccuracy"] or 0) > 19:
            continue
        line=footprint.boundary.interpolate(footprint.boundary.project(Point(eye)))
        target=np.array(line.coords[0])
        ray=target-eye
        dist=np.linalg.norm(ray)
        if not 5.5 <= dist <= 30:
            continue
        ray/=dist
        align=float(look @ ray)
        if align < .64:
            # Aim at another visible part of the same outline before rejecting a frame.
            interior=np.array(footprint.representative_point().coords[0])
            center_ray=interior-eye
            center_ray/=np.linalg.norm(center_ray)
            align=float(look@center_ray)
            if align < .73:
                continue
        visible=LineString((eye+ray*.5,target-ray*.6))
        blocked=any(keys[j]!=feature and visible.intersection(shapes[j]).length > .85
                    for j in scene.query(visible,predicate="intersects"))
        if blocked:
            continue
        score=align*.9 - dist*.014 + (camera["heading"]!="0")*.13
        targets[feature].append((score,id,float(dist),"reported heading" if yaw else "sequence motion"))
picks={}
for feature,items in targets.items():
    for score,id,dist,heading in sorted(items,reverse=True)[:2]:
        camera=cameras[id]
        entry=picks.setdefault(id,dict(id=id,sequence=camera["sequenceId"],capture_date=camera["shotDate"],
                                       score=score,features=[]))
        entry["features"].append(dict(id=feature,name=coverage[feature]["name"],distance_m=dist,heading=heading))
# One initial image per branch where possible, so a single drive does not dominate the cache.
ordered=sorted(picks.values(),key=lambda row:(-len(row["features"]),-row["score"]))
counts=defaultdict(int)
sample=[]
for row in ordered:
    if counts[row["sequence"]] >= 3:
        continue
    counts[row["sequence"]]+=1
    sample.append(row)
    if len(sample)==24:
        break
print(len(targets),"previously uncovered features with camera candidates;",len(sample),"frames chosen",flush=True)


def fetch(row):
    try:
        return dict(row,status="downloaded",**{k:v for k,v in store(street(row),OUT).items() if k not in row})
    except (OSError,ValueError,KeyError,TypeError) as error:
        return dict(row,status=str(error))


with ThreadPoolExecutor(max_workers=3) as pool:
    rows=list(pool.map(fetch,sample))
(OUT/"receipt.json").write_text(json.dumps(dict(
    previous_uncovered_with_projected_candidate=len(targets),
    role="Screened by geographic sightlines and camera direction estimates. Confirm actual visible facades.",
    photos=rows),indent=2)+"\n")
kept=[r for r in rows if r["status"]=="downloaded"]
if kept:
    image=Image.new("RGB",(1400,190*((len(kept)+4)//5)),"#f4f4f0")
    draw=ImageDraw.Draw(image)
    for idx,r in enumerate(kept):
        x,y=idx%5*280,idx//5*190
        with Image.open(OUT/r["file"]) as raw:
            fit=ImageOps.contain(raw,(272,150))
            image.paste(fit,(x+(280-fit.width)//2,y))
        row=r["features"][0]
        draw.text((x+4,y+156),f'{r["id"]}   {row["name"] or row["id"]}',fill="#232425")
        draw.text((x+4,y+171),f'{row["distance_m"]:.1f} m   {row["heading"]}',fill="#454645")
    image.save(OUT/"contact-sheet.jpg",quality=91)
print(len(kept),"ground frames downloaded",flush=True)
