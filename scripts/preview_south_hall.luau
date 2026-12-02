-- Build a local edit-mode preview from the companion place produced by preview_south_hall.py.
local asset = game:GetService("AssetService")
local encoding = game:GetService("EncodingService")
local http = game:GetService("HttpService")
local data = game:GetService("ServerStorage"):FindFirstChild("SouthHallPreviewData")
local function readBlob(folder)
    local chunks = folder:GetChildren()
    table.sort(chunks, function(a, b) return a.Name < b.Name end)
    local text = table.create(#chunks)
    for n, item in chunks do text[n] = item.Value end
    return encoding:Base64Decode(buffer.fromstring(table.concat(text)))
end
local function vector3(t) return Vector3.new(t[1], t[2], t[3]) end
local function bake(editable)
    local result, content = asset:CreateDataModelContentAsync(Content.fromObject(editable))
    assert(result == Enum.CreateContentResult.Success and content.SourceType == Enum.ContentSourceType.Opaque, tostring(result))
    return content
end
-- glTF COLOR_0 stores linear-light values. EditableMesh takes display-encoded
-- Color3 values; map RGB once and keep the packed linear alpha unchanged.
local displayChannel = table.create(256)
for byte = 0, 255 do
    local linear = byte / 255
    displayChannel[byte] = if linear <= 0.0031308 then 12.92 * linear else 1.055 * linear^(1/2.4) - 0.055
end
local function buildMesh(info, bytes)
    local vertices, normals, uvs = info.counts[1], info.counts[2], info.counts[3]
    local pos = 0
    local function read3()
        local v = Vector3.new(buffer.readf32(bytes, pos),buffer.readf32(bytes, pos+4),buffer.readf32(bytes, pos+8))
        pos += 12
        return v
    end
    local mesh = assert(asset:CreateEditableMesh(), "Studio exhausted its editable mesh allocation")
    local positions, shading, texture = table.create(vertices), table.create(normals), table.create(uvs)
    for i=1, vertices do positions[i] = mesh:AddVertex(read3()) end
    for i=1, normals do shading[i] = mesh:AddNormal(read3()) end
    for i=1, uvs do
        texture[i] = mesh:AddUV(Vector2.new(buffer.readf32(bytes,pos), buffer.readf32(bytes,pos+4)))
        pos += 8
    end
    local colors = {}
    for i=1,info.counts[4] or 0 do
        colors[i] = mesh:AddColor(Color3.new(
            displayChannel[buffer.readu8(bytes,pos)],
            displayChannel[buffer.readu8(bytes,pos+1)],
            displayChannel[buffer.readu8(bytes,pos+2)]
        ),buffer.readu8(bytes,pos+3)/255)
        pos += 4
    end
    local stride = #colors > 0 and 8 or 6
    assert(pos + info.faces * stride * 3 == buffer.len(bytes), "Packed face data length")
    local function index(offset) return buffer.readu16(bytes,pos+offset)+1 end
    for f=1, info.faces do
        local fi = mesh:AddTriangle(positions[index(0)], positions[index(stride)], positions[index(2*stride)])
        mesh:SetFaceNormals(fi, {shading[index(2)], shading[index(stride+2)], shading[index(2*stride+2)]})
        mesh:SetFaceUVs(fi, {texture[index(4)], texture[index(stride+4)], texture[index(2*stride+4)]})
        if #colors > 0 then
            mesh:SetFaceColors(fi,{colors[index(6)],colors[index(stride+6)],colors[index(2*stride+6)]})
        end
        pos += 3*stride
        if f%3500 == 0 then task.wait() end
    end
    mesh:RemoveUnused()
    assert(#mesh:GetFaces() == info.faces, info.name .. " face count")
    local content = bake(mesh)
    mesh:Destroy()
    local part = asset:CreateMeshPartAsync(content, {CollisionFidelity = Enum.CollisionFidelity.Box, RenderFidelity = Enum.RenderFidelity.Precise})
    assert(part.MeshContent.SourceType == Enum.ContentSourceType.Opaque)
    part.Name, part.Anchored = info.name, true
    part.CFrame, part.CanCollide = CFrame.new(vector3(info.center)), false
    part.Color = Color3.new(1,1,1)
    return part
end
local function checkSurface(part, info, meta)
    local surface = assert(part:FindFirstChildOfClass("SurfaceAppearance"))
    local mesh = assert(asset:CreateEditableMeshAsync(part.MeshContent))
    local ids = mesh:GetUVs()
    local lo, hi = Vector2.new(math.huge,math.huge), Vector2.new(-math.huge,-math.huge)
    for _, id in ids do
        local uv = mesh:GetUV(id)
        lo = Vector2.new(math.min(lo.X,uv.X),math.min(lo.Y,uv.Y))
        hi = Vector2.new(math.max(hi.X,uv.X),math.max(hi.Y,uv.Y))
    end
    local faces = #mesh:GetFaces()
    mesh:Destroy()
    assert(faces == info.faces)
    local maps = {}
    for role,key in meta.materials[info.material] do
        local image = assert(asset:CreateEditableImageAsync(surface[role .. "Content"]))
        local pixels = image:ReadPixelsBuffer(Vector2.zero,image.Size)
        local same = buffer.tostring(pixels) == buffer.tostring(readBlob(data.Images:FindFirstChild(key)))
        maps[role] = {width=image.Size.X,height=image.Size.Y,identical=same}
        image:Destroy()
    end
    print("WBLX_SURFACE",http:JSONEncode({part=part.Name,faces=faces,uvMin={lo.X,lo.Y},uvMax={hi.X,hi.Y},maps=maps}))
end
local function preview()
    assert(data, "Launch Studio with the local South Hall source place")
    local meta = http:JSONDecode(data.manifest.Value)
    local baked = {}
    for key, dimensions in meta.images do
        local im = assert(asset:CreateEditableImage({Size=Vector2.new(dimensions[1], dimensions[2])}))
        local bytes = readBlob(data.Images:FindFirstChild(key))
        assert(buffer.len(bytes) == dimensions[1]*dimensions[2]*4)
        im:WritePixelsBuffer(Vector2.zero, im.Size, bytes)
        baked[key] = bake(im)
        im:Destroy()
    end
    local model = Instance.new("Model")
    model.Name = meta.title or "South Hall | UC Berkeley"
    model:SetAttribute("GLBSHA256", meta.sha256)
    local triangles = 0
    for n, info in meta.meshes do
        local mesh = buildMesh(info, readBlob(data.Geometry:FindFirstChild(info.key)))
        if info.material then
            local surface = Instance.new("SurfaceAppearance")
            surface.Name = info.material
            for role, key in meta.materials[info.material] do
                surface[role .. "Content"] = baked[key]
                assert(surface[role .. "Content"].SourceType == Enum.ContentSourceType.Opaque)
            end
            surface.Parent = mesh
        end
        mesh.Parent = model
        if meta.checkSurface == info.name then checkSurface(mesh,info,meta) end
        triangles += info.faces
        if n%10 == 0 then print("WBLX_PROGRESS", n, #meta.meshes, triangles) end
    end
    local lighting=game:GetService("Lighting")
    lighting.ClockTime=meta.clockTime or 14.5
    lighting.Brightness=2.1
    lighting.EnvironmentDiffuseScale=0.75
    lighting.EnvironmentSpecularScale=0.8
    local floor=Instance.new("Part")
    floor.Name="Preview ground"
    floor.Anchored=true
    floor.Color=Color3.fromRGB(113,128,101)
    floor.Material=Enum.Material.Grass
    floor.Size=Vector3.new(350,1,350)
    floor.Position=Vector3.new(0,-0.5,0)
    if not meta.camera then floor.Parent=workspace else floor:Destroy() end
    model.Parent=workspace
    local camera=workspace.CurrentCamera
    camera.CameraType=Enum.CameraType.Fixed
    camera.FieldOfView=48
    camera.CFrame=CFrame.lookAt(Vector3.new(211,27,78),Vector3.new(-10,34,6))
    camera.Focus=CFrame.new(-10,34,6)
    if meta.camera then
        camera.CFrame=CFrame.lookAt(vector3(meta.camera.eye),vector3(meta.camera.target))
        camera.Focus=CFrame.new(vector3(meta.camera.target))
    end
    -- Return editor navigation after placing its camera.
    camera.CameraType=Enum.CameraType.Custom
    local _, size = model:GetBoundingBox()
    local target = vector3(meta.bounds[2])-vector3(meta.bounds[1])
    assert((size-target).Magnitude < .05, "Native bounding box differs: "..tostring(size).." vs "..tostring(target))
    assert(#model:GetChildren()==#meta.meshes)
    print("WBLX_NATIVE",http:JSONEncode({source=meta.sha256,parts=#model:GetChildren(),triangles=triangles,
        sizeStuds={size.X,size.Y,size.Z},camera=tostring(camera.CFrame),version=version()}))
    data:Destroy()
    print("WBLX_COMPLETE", #meta.meshes, triangles)
end
local ok,message=xpcall(preview,debug.traceback)
if not ok then print("WBLX_FAILED",message) end
