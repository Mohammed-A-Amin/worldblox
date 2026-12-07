"""Capture before and after at matched metric cameras in one Studio viewport per site."""
import argparse
import base64
import json
from pathlib import Path
import runpy
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from worldblox.terrain import TerrainFaces
from worldblox.studio import folder
from worldblox.studio_preview import RUNTIME

api=runpy.run_path(str(RUNTIME/"open_preview.py"))
Studio,APP=api["Studio"],api["APP"]


def joined_place(path, run_id, arms=("Baseline","Candidate")):
    root=ET.Element("roblox",version="4")
    folder(root,"Workspace","Workspace")
    storage=folder(root,"ReplicatedStorage","ReplicatedStorage")
    for label in arms:
        source=next((path/label).glob("*.rbxlx"))
        payload=ET.parse(source).find('Item[@class="ReplicatedStorage"]/Item')
        payload.find("Properties/string").text=label
        storage.append(payload)
    label=f"{path.name} - Matched Capture"
    place=path/(label + (f" {run_id}" if run_id else "") + ".rbxlx")
    ET.ElementTree(root).write(place,encoding="utf-8",xml_declaration=True)
    return place


def street_height_cameras(path,cameras):
    baseline=path/"baseline-source"
    manifest=json.loads((baseline/"manifest.json").read_text())
    origin=manifest["assembled_origin_east_up_south_m"]
    scale=manifest["meters_per_stud"]
    for view in cameras:
        eye=view["eye"]
        xz=np.array([[eye[0]*scale+origin[0],eye[2]*scale+origin[2]]])
        for tile in manifest["tiles"]:
            w,n,e,s=tile["bounds_east_south_m"]
            if w<=xz[0,0]<=e and n<=xz[0,1]<=s:
                heights=np.load(baseline/"terrain"/(tile["id"]+".npy"))
                ground=TerrainFaces((w,n,e,s),heights).height(xz)[0]
                dy=(ground+1.65-origin[1])/scale-eye[1]
                view["eye"][1]+=dy
                view["target"][1]+=dy
                break
    return cameras


def capture(path, street_height=False, run_id="", campus=False, realism=False):
    arms=("Baseline","Geometry","Materials","Both") if realism else (
        ("Baseline","MapOnly","PhotoTrial") if campus else ("Baseline","Candidate"))
    place=joined_place(path,run_id,arms)
    report=json.loads((path/("controls.json" if realism else "accuracy.json")).read_text())
    active=arms[-1]
    expected=json.loads((path/active/"conversion.json").read_text())["sources"][0]["sha256"]
    out=path/("Walk-height views" if street_height else "Studio views")
    out.mkdir(exist_ok=True)
    poses={}
    for arm in arms:
        if realism or campus:
            poses[arm]=report["views" if realism else "matched_cameras"]
            continue
        source=next((path/arm).glob("*.rbxlx"))
        item=next(i for i in ET.parse(source).iter("Item")
                  if i.findtext('Properties/string[@name="Name"]')=="LocalFacadePlacements")
        poses[arm]=json.loads(item.findtext('Properties/string[@name="Value"]'))["views"]

    if street_height and not (campus or realism):
        street_height_cameras(path,poses["Baseline"])

    with subprocess.Popen([APP/"Contents/MacOS/StudioMCP"],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True) as bridge:
        try:
            studio=Studio(bridge)
            studio.initialize()
            for attempt in range(130):
                targets=json.loads(studio.call("list_roblox_studios")[0]["text"])["studios"]
                target=next((x for x in targets if x.get("file")==place.name and x.get("mode")=="Edit"),None)
                if target:
                    break
                if attempt in (0,30,75) and not place.with_suffix(".rbxlx.lock").exists():
                    subprocess.run(["open","-a",APP,place.resolve()],check=True)
                time.sleep(1)
            else:
                raise RuntimeError(f"No Studio window for {place.name}")

            def edit(code):
                return studio.call("execute_luau",studio_id=target["id"],datamodel_type="Edit",code=code)[0]["text"]

            check=edit(f"return game.HttpService:JSONDecode(game.ReplicatedStorage.{active}.manifest.Value).sources[1].sha256")
            if check!=expected:
                raise RuntimeError("The capture window contains a different build")
            runs={}
            for arm,cameras in poses.items():
                edit(f"""local data=game.ReplicatedStorage.{arm}
local earlier=workspace:FindFirstChild("Worldblox Preview")
if earlier then earlier:Destroy() end
data:SetAttribute("Ready","building")
task.spawn(function()
    local ok,result=pcall(function() return require(data.Build).build() end)
    data:SetAttribute("Ready",ok and "ready" or tostring(result))
end)
return "started" """)
                for _ in range(100):
                    status=edit(f'return game.ReplicatedStorage.{arm}:GetAttribute("Ready")')
                    if status!="building":
                        break
                    time.sleep(.8)
                if status!="ready":
                    raise RuntimeError(f"{path.name} {arm} failed: {status}")
                shots=[]
                for shot in cameras:
                    eye=",".join(map(str,shot["eye"]))
                    at=",".join(map(str,shot["target"]))
                    edit(f"""local c=workspace.CurrentCamera
local at=Vector3.new({at})
c.CFrame=CFrame.lookAt(Vector3.new({eye}),at);c.FieldOfView=55;c.Focus=CFrame.new(at)
return tostring(c.CFrame.Position)""")
                    time.sleep(.8)
                    label=f"{arm} - {shot['id']}"
                    entries=studio.call("screen_capture",studio_id=target["id"],capture_id=label)
                    image=next((item for item in entries if item["type"]=="image"),None)
                    if image is None:
                        raise RuntimeError(entries)
                    (out/(label+".jpg")).write_bytes(base64.b64decode(image["data"]))
                    shots.append(label)
                runs[arm]=json.loads(edit("""local r=workspace["Worldblox Preview"]
local count=0
for _,item in r:GetDescendants() do if item:IsA("MeshPart") then count+=1 end end
return game.HttpService:JSONEncode({assets=count,modules=r:GetAttribute("ModuleCount"),
version=version(),boundsError=r:GetAttribute("BoundsErrorStuds")})"""))
                runs[arm]["shots"]=shots
                print(path.name,arm,runs[arm],flush=True)
            (out/"studio-audit.json").write_text(json.dumps(runs,indent=2)+"\n")
        finally:
            bridge.terminate()
    panel(path,out,report["views" if realism else "matched_cameras"],street_height,arms)


def panel(path,out,views,street_height,arms=("Baseline","Candidate")):
    font=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",20)
    width=520
    canvas=None
    for row,v in enumerate(views):
        for col,arm in enumerate(arms):
            with Image.open(out/f"{arm} - {v['id']}.jpg") as source:
                im=source.convert("RGB")
                im.thumbnail((width,540),Image.Resampling.LANCZOS)
            if canvas is None:
                height=im.height
                canvas=Image.new("RGB",(len(arms)*(width+16)+18,len(views)*(height+55)+26),"white")
                draw=ImageDraw.Draw(canvas)
            x,y=16+col*(width+16),12+row*(height+55)
            draw.text((x,y),f"{v['id']} · {arm}",font=font,fill="#22282c")
            canvas.paste(im,(x,y+34))
    canvas.save(path/("Walk-height Studio views.jpg" if street_height else "Matched Studio views.jpg"),quality=93)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("site_directory",type=Path)
    p.add_argument("--street-height",action="store_true",help="Normalize eye height above each terrain for visual review")
    p.add_argument("--run-id",default="",help="Use a separate scratch window for an updated place")
    p.add_argument("--campus-pilot",action="store_true",help="Capture the frozen regional, map-only and photo trial arms")
    p.add_argument("--realism",action="store_true",help="Capture the geometry and materials factorial study")
    args=p.parse_args()
    capture(args.site_directory,args.street_height,args.run_id,args.campus_pilot,args.realism)
