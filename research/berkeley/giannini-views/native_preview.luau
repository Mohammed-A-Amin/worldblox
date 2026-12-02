-- Run in edit mode on the companion local place. All mesh content lives in that place.
local storage = game:GetService("ServerStorage"):WaitForChild("GianniniPreview")
local asset = game:GetService("AssetService")
local http = game:GetService("HttpService")
local encoding = game:GetService("EncodingService")
local function v(a) return Vector3.new(a[1], a[2], a[3]) end
local function open()
    local meta = http:JSONDecode(storage.manifest.Value)
    local model = Instance.new("Model")
    model.Name = "Giannini Hall | measured entrance surface"
    local faces = 0
    for _, part in meta.parts do
        local pieces = storage:FindFirstChild(part.name):GetChildren()
        table.sort(pieces, function(a, b) return a.Name < b.Name end)
        local chunks = {}
        for _, item in pieces do table.insert(chunks, item.Value) end
        local blob = encoding:Base64Decode(buffer.fromstring(table.concat(chunks)))
        assert(buffer.len(blob) == part.vertices * 12 + part.faces * 6)
        local mesh = assert(asset:CreateEditableMesh())
        local ids = table.create(part.vertices)
        for i = 1, part.vertices do
            local p = (i-1)*12
            ids[i] = mesh:AddVertex(Vector3.new(buffer.readf32(blob,p),buffer.readf32(blob,p+4),buffer.readf32(blob,p+8)))
        end
        for i = 1, part.faces do
            local p = part.vertices*12+(i-1)*6
            mesh:AddTriangle(ids[1+buffer.readu16(blob,p)],ids[1+buffer.readu16(blob,p+2)],ids[1+buffer.readu16(blob,p+4)])
            if i%3500 == 0 then task.wait() end
        end
        assert(#mesh:GetFaces() == part.faces)
        local status, content = asset:CreateDataModelContentAsync(Content.fromObject(mesh))
        assert(status == Enum.CreateContentResult.Success and content.SourceType == Enum.ContentSourceType.Opaque)
        mesh:Destroy()
        local obj = asset:CreateMeshPartAsync(content, {CollisionFidelity=Enum.CollisionFidelity.Box,RenderFidelity=Enum.RenderFidelity.Precise})
        obj.Name, obj.Anchored, obj.CanCollide = part.name, true, false
        obj.Color = Color3.fromRGB(195,195,186)
        obj.CFrame, obj.Parent = CFrame.new(v(part.center)), model
        faces += part.faces
    end
    model.Parent = workspace
    local box, size = model:GetBoundingBox()
    assert((size - (v(meta.bounds[2])-v(meta.bounds[1]))).Magnitude < .05)
    local camera = workspace.CurrentCamera
    camera.CameraType = Enum.CameraType.Fixed
    camera.CFrame = CFrame.lookAt(box.Position + Vector3.new(74,9,38),box.Position)
    camera.Focus = CFrame.new(box.Position)
    camera.CameraType = Enum.CameraType.Custom
    storage:Destroy()
    print("GIANNINI_NATIVE "..http:JSONEncode({source=meta.source,parts=#model:GetChildren(),triangles=faces,
        size_studs={size.X,size.Y,size.Z},engine=version()}))
end
local ok, why = xpcall(open,debug.traceback)
if not ok then print("GIANNINI_FAILED "..tostring(why)) end
