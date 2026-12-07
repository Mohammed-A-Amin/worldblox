local data=script.Parent
local http=game:GetService("HttpService")
local recipe=http:JSONDecode(data.LocalFacadePlacements.Value)
local assembly=root.Assembly
local templates={}
for _, asset in recipe.kits do
    local container=assembly:FindFirstChild("Kit-"..asset)
    local part=container:FindFirstChildWhichIsA("MeshPart")
    part.Parent=nil
    templates[asset]=part
    container:Destroy()
end
local groups={}
local facades=Instance.new("Folder")
facades.Name="Facade modules"
facades.Parent=root
local count=0
local function place(item)
    local model=groups[item.feature]
    if not model then
        model=Instance.new("Model")
        model.Name=item.feature
        model.Parent=facades
        groups[item.feature]=model
    end
    local template=templates[item.kit]
    local part=template:Clone()
    local dx,dz=table.unpack(item.along)
    local scale=Vector3.new(item.widthScale or 1,item.heightScale or 1,item.depthScale or 1)
    local center=template.Position
    part.Name=item.id
    part:SetAttribute("Source","procedural")
    part:SetAttribute("Kit",item.kit)
    part.Size=template.Size*scale
    part.CFrame=CFrame.fromMatrix(Vector3.new(table.unpack(item.xyz))/.28,Vector3.new(dx,0,dz),
        Vector3.yAxis,Vector3.new(-dz,0,dx))*CFrame.new(center*scale)
    part.Parent=model
    count+=1
    if count%192==0 then task.wait() end
end
local batches=data:FindFirstChild("FacadeBatches")
if batches then
    local chunks=batches:GetChildren()
    table.sort(chunks,function(a,b) return a.Name<b.Name end)
    for _, chunk in chunks do
        for _, item in http:JSONDecode(chunk.Value) do place(item) end
    end
else
    for _, item in recipe.modules do place(item) end
end
for _, template in templates do template:Destroy() end
root:SetAttribute("ModuleCount",count)
if not game:GetService("RunService"):IsRunning() then
    local camera=workspace.CurrentCamera
    local view=recipe.views[1]
    local target=Vector3.new(table.unpack(view.target))
    camera.CFrame=CFrame.lookAt(Vector3.new(table.unpack(view.eye)),target)
    camera.Focus=CFrame.new(target)
    camera.FieldOfView=55
end
