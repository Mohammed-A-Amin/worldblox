-- Local edit-mode companion to the packed place. The place stores all source geometry.
local asset = game:GetService("AssetService")
local http = game:GetService("HttpService")
local encoding = game:GetService("EncodingService")
local data = game:GetService("ServerStorage"):WaitForChild("GianniniComparison")
local function vec(a) return Vector3.new(a[1], a[2], a[3]) end
local function numbers(v) return {v.X,v.Y,v.Z} end

local function decodePart(p)
    local values = data:FindFirstChild(p.key):GetChildren()
    table.sort(values,function(a,b) return a.Name<b.Name end)
    local chunks = {}
    for _, c in values do table.insert(chunks,c.Value) end
    local buf = encoding:Base64Decode(buffer.fromstring(table.concat(chunks)))
    assert(buffer.len(buf)==p.vertices*12+p.faces*6)
    local mesh = assert(asset:CreateEditableMesh())
    local ids = table.create(p.vertices)
    for i=1,p.vertices do
        local k=(i-1)*12
        ids[i]=mesh:AddVertex(Vector3.new(buffer.readf32(buf,k),buffer.readf32(buf,k+4),buffer.readf32(buf,k+8)))
    end
    for i=1,p.faces do
        local k=p.vertices*12+(i-1)*6
        mesh:AddTriangle(ids[1+buffer.readu16(buf,k)],ids[1+buffer.readu16(buf,k+2)],ids[1+buffer.readu16(buf,k+4)])
        if i%3500==0 then task.wait() end
    end
    assert(#mesh:GetFaces()==p.faces)
    local result,opaque=asset:CreateDataModelContentAsync(Content.fromObject(mesh))
    assert(result==Enum.CreateContentResult.Success and opaque.SourceType==Enum.ContentSourceType.Opaque)
    mesh:Destroy()
    local obj=asset:CreateMeshPartAsync(opaque,{RenderFidelity=Enum.RenderFidelity.Precise,CollisionFidelity=Enum.CollisionFidelity.Box})
    obj.Name=p.name
    obj.Color=Color3.fromRGB(p.color[1],p.color[2],p.color[3])
    obj.Anchored=true
    obj.CanCollide=false
    obj.DoubleSided=true
    obj.CFrame=CFrame.new(vec(p.center))
    return obj
end

local function label(spec,group)
    local anchor=Instance.new("Part")
    anchor.Name=spec.label
    anchor.Transparency=1
    anchor.Size=Vector3.new(.05,.05,.05)
    anchor.Anchored=true
    anchor.CanCollide=false
    anchor.CanQuery=false
    anchor.Position=vec(spec.label_position)
    anchor.Parent=group
    local gui=Instance.new("BillboardGui")
    gui.Name="Label"
    gui.Size=UDim2.fromOffset(165,26)
    gui.AlwaysOnTop=true
    gui.Adornee=anchor
    gui.Parent=anchor
    local text=Instance.new("TextLabel")
    text.Text=spec.label
    text.Font=Enum.Font.GothamMedium
    text.TextSize=15
    text.BackgroundColor3=Color3.fromRGB(38,42,47)
    text.BackgroundTransparency=.20
    text.TextColor3=Color3.fromRGB(250,250,250)
    text.BorderSizePixel=0
    text.Size=UDim2.fromScale(1,1)
    text.Parent=gui
    return text
end

local function show()
    local meta=http:JSONDecode(data.manifest.Value)
    local group=Instance.new("Folder");group.Name="Giannini | equal-scale comparison"
    local labels=Instance.new("Folder");labels.Name="Labels";labels.Parent=group
    local receipt={engine=version(),models={},meters_per_stud=meta.meters_per_stud,spacing_m=meta.spacing_m}
    for _,spec in meta.models do
        local model=Instance.new("Model");model.Name=spec.label
        for _,p in spec.parts do decodePart(p).Parent=model end
        local cf,size=model:GetBoundingBox()
        local sourceMin,sourceMax=vec(spec.bounds[1]),vec(spec.bounds[2])
        assert((size-(sourceMax-sourceMin)).Magnitude<.05,"Native size mismatch "..spec.key)
        assert((cf.Position-(sourceMax+sourceMin)/2).Magnitude<.05,"Native position mismatch "..spec.key)
        model.Parent=group
        label(spec,labels)
        table.insert(receipt.models,{name=model.Name,source=spec.source,triangles=spec.triangles,parts=#model:GetChildren(),
            center_studs=numbers(cf.Position),size_studs=numbers(size),translation_studs=spec.offset_studs})
    end
    group.Parent=workspace
    local cam=workspace.CurrentCamera
    local viewport=cam.ViewportSize
    local right=vec(meta.right)
    local focus=vec(meta.camera.target)
    local half=vec(meta.camera.half_extent)
    local angle=math.rad(48)
    local aspect=math.max(.55,viewport.X/math.max(1,viewport.Y))
    local dist=half.Z+1.18*math.max((half.Y+4)/math.tan(angle/2),(half.X+2)/(math.tan(angle/2)*aspect))
    cam.CameraType=Enum.CameraType.Fixed
    cam.FieldOfView=48
    cam.CFrame=CFrame.lookAt(focus+vec(meta.front)*dist+Vector3.new(0,2,0),focus)
    cam.Focus=CFrame.new(focus)
    cam.CameraType=Enum.CameraType.Custom
    receipt.viewport={viewport.X,viewport.Y}
    receipt.labels={}
    for _,spec in meta.models do
        local here,visible=cam:WorldToViewportPoint(vec(spec.label_position))
        assert(visible,"Label offscreen "..spec.key)
        table.insert(receipt.labels,{name=spec.label,x=here.X,y=here.Y})
    end
    assert(receipt.labels[1].x<receipt.labels[2].x,"Incorrect comparison order")
    local left=vec(meta.models[1].offset_studs)
    local rightOffset=vec(meta.models[2].offset_studs)
    receipt.measured_spacing_m=(rightOffset-left):Dot(right)*meta.meters_per_stud
    assert(math.abs(receipt.measured_spacing_m-meta.spacing_m)<.001)
    data:Destroy()
    print("PORTAL_COMPARE_OK "..http:JSONEncode(receipt))
end
local ok,why=xpcall(show,debug.traceback)
if not ok then print("PORTAL_COMPARE_FAILED "..tostring(why)) end
