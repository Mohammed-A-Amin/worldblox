"""Capture all treatments in the same file, viewport and engine session."""
import argparse
import base64
import json
from pathlib import Path
import runpy
import subprocess
import time

from worldblox.studio_preview import RUNTIME

bridge_api=runpy.run_path(str(RUNTIME/"open_preview.py"))
Studio,APP=bridge_api["Studio"],bridge_api["APP"]

SWAP = """
local rs=game:GetService("ReplicatedStorage")
local arm=rs:FindFirstChild("ARM")
local old=workspace:FindFirstChild("Worldblox Preview")
if old then old:Destroy() end
workspace.Terrain:Clear()
arm:SetAttribute("Stage","Building")
task.spawn(function()
    local ok, answer=pcall(function() return require(arm.Build).build() end)
    arm:SetAttribute("Stage",ok and "Ready" or tostring(answer))
end)
return "started"
"""
INSPECT = """
local http=game:GetService("HttpService")
local arm=game:GetService("ReplicatedStorage").ARM
local plan=http:JSONDecode(arm.BenchmarkPlan.Value)
local meta=http:JSONDecode(arm.manifest.Value)
local root=workspace["Worldblox Preview"]
local total,modules=0,0
local pts={}
for _,obj in root:GetDescendants() do
    if obj:IsA("MeshPart") then
        total+=1
        local label=obj:GetAttribute("Kit") and obj.Name or obj.Parent.Name
        if label:match("^facade%-") or label:match("^cornice%-") then
            modules+=1
            pts[label]=obj.Position
        end
    end
end
local camera=workspace.CurrentCamera
local viewCounts={}
for _,view in plan.poses do
    if plan.wallModules[view.id] then
        camera.FieldOfView=55
        camera.CFrame=CFrame.lookAt(Vector3.new(table.unpack(view.eye)),Vector3.new(table.unpack(view.target)))
        local count=0
        for _, label in plan.wallModules[view.id] do
            local pos=pts[label]
            if pos then
                local _,visible=camera:WorldToViewportPoint(pos)
                if visible then count+=1 end
            end
        end
        viewCounts[view.id]=count
    end
end
local samples={}
local params=RaycastParams.new()
params.FilterType=Enum.RaycastFilterType.Include
params.IgnoreWater=true
local ground={workspace.Terrain}
if "ARM"~="Native" then
    ground={}
    for _,node in root.Assembly:GetChildren() do
        if node.Name:match("_ground$") then table.insert(ground,node) end
    end
    -- The exact source ground heights were measured from the terrain facets before export.
end
params.FilterDescendantsInstances=ground
for index,probe in plan.probes do
    local y=probe.height
    if "ARM"=="Native" then
        local hit=workspace:Raycast(Vector3.new(probe.xz[1],probe.height+170,probe.xz[2]),
            Vector3.new(0,-340,0),params)
        y=hit and hit.Position.Y
    end
    samples[index]={y=y,groundHit=y~=nil}
end
local triangles=meta.triangles
if "ARM"=="Native" then
    for _,info in meta.meshes do if info.node:match("^Kit%-") then triangles-=info.faces end end
    triangles+=plan.moduleTriangles
end
local _,size=root:GetBoundingBox()
return http:JSONEncode({engine=version(),recipe=plan.recipeHash,parts=total,
    images=meta.images,triangles=triangles,modules=modules,viewCounts=viewCounts,
    decoration=workspace.Terrain.Decoration,viewport={camera.ViewportSize.X,camera.ViewportSize.Y},
    boundsErrorStuds=root:GetAttribute("BoundsErrorStuds"),
    light={game.Lighting.ClockTime,game.Lighting.Brightness},
    probeSamples=samples})
"""
AUDIT = """
local arm=game.ReplicatedStorage.ARM
arm:SetAttribute("Audit","Running")
task.spawn(function()
    local ok,value=pcall(function() return require(arm.Build).audit() end)
    arm:SetAttribute("Audit",ok and game:GetService("HttpService"):JSONEncode(value) or "error: "..tostring(value))
end)
return "started"
"""


def vector(xyz):
    return "Vector3.new("+",".join(map(str,xyz))+")"


def run(site_dir, arms):
    site=site_dir.name
    capture=site_dir/f"{site} - Benchmark Capture.rbxlx"
    recipe=json.loads((site_dir/"scene-recipe.json").read_text())
    output=site_dir/"captures"
    output.mkdir(exist_ok=True)
    with subprocess.Popen([APP/"Contents/MacOS/StudioMCP"],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True) as bridge:
        try:
            studio=Studio(bridge)
            studio.initialize()
            for attempt in range(100):
                targets=json.loads(studio.call("list_roblox_studios")[0]["text"])["studios"]
                found=[s for s in targets if s.get("file")==capture.name and s.get("mode")=="Edit"]
                if found:
                    studio_id=found[0]["id"]
                    break
                if attempt in (0,35) and not capture.with_suffix(".rbxlx.lock").exists():
                    subprocess.run(["open","-a",APP,capture.resolve()],check=True)
                time.sleep(1)
            else:
                raise RuntimeError(f"{capture.name} did not connect to Studio")

            def edit(source):
                return studio.call("execute_luau",studio_id=studio_id,datamodel_type="Edit",code=source)[0]["text"]

            def wait(arm, attribute, processing):
                for _ in range(150):
                    value=edit(f'return game.ReplicatedStorage.{arm}:GetAttribute("{attribute}")')
                    if value!=processing:
                        return value
                    time.sleep(1)
                raise RuntimeError(f"{arm} timed out on {attribute}")

            for arm in arms:
                packed_hash = edit(f"""return game.HttpService:JSONDecode(
game.ReplicatedStorage.{arm}.BenchmarkPlan.Value).recipeHash""")
                if packed_hash != recipe["digest"]:
                    raise RuntimeError(f"{site} {arm} is open with a different recipe")
                edit(SWAP.replace("ARM",arm))
                stage=wait(arm,"Stage","Building")
                if stage!="Ready":
                    raise RuntimeError(f"{site} {arm}: {stage}")
                receipt=json.loads(edit(INSPECT.replace("ARM",arm)))
                (output/f"{arm}.json").write_text(json.dumps(receipt,indent=2))
                print(f"{site} {arm}: {receipt['parts']} MeshParts, {receipt['triangles']} triangles",flush=True)
                for view in recipe["poses"]:
                    edit(f"""local c=workspace.CurrentCamera
c.FieldOfView=55
c.CFrame=CFrame.lookAt({vector(view['eye'])},{vector(view['target'])})
c.Focus=CFrame.new({vector(view['target'])})
return tostring(c.CFrame.Position)""")
                    names=[f"{arm} - {view['id']}"]
                    if view["id"]=="Facade front":
                        names.append(names[0]+" - repeat")
                    for name in names:
                        time.sleep(.65)
                        result=studio.call("screen_capture",studio_id=studio_id,capture_id=name)
                        image=next((block for block in result if block["type"]=="image"),None)
                        if image is None:
                            raise RuntimeError(result)
                        (output/f"{name}.jpg").write_bytes(base64.b64decode(image["data"]))
                if arm=="GLB" or arm=="Control":
                    edit(AUDIT.replace("ARM",arm))
                    audit=json.loads(wait(arm,"Audit","Running"))
                    (output/f"{arm}-readback.json").write_text(json.dumps(audit,indent=2))
                    print(f"{site} {arm}: {audit['triangles']} verified triangles",flush=True)
        finally:
            bridge.terminate()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("site_directory",type=Path)
    p.add_argument("--arms",nargs="+",choices=("GLB","Control","Native"),default=("GLB","Control","Native"))
    args=p.parse_args()
    run(args.site_directory,args.arms)
