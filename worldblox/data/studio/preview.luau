local asset = game:GetService("AssetService")
local encoding = game:GetService("EncodingService")
local http = game:GetService("HttpService")
local data = script.Parent
local runService = game:GetService("RunService")
local preview = {}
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
    assert(#mesh:GetFaces() == info.faces, info.node .. " face count")
    local authoredSize = mesh:GetSize()
    local content = bake(mesh)
    mesh:Destroy()
    local collision = if info.walkable then Enum.CollisionFidelity.PreciseConvexDecomposition else Enum.CollisionFidelity.Box
    local part = asset:CreateMeshPartAsync(content, {CollisionFidelity = collision, RenderFidelity = Enum.RenderFidelity.Precise})
    assert(part.MeshContent.SourceType == Enum.ContentSourceType.Opaque)
    part.Name, part.Anchored = "Mesh " .. info.chunk, true
    if info.walkable then
        -- Convex decomposition can round the reported bounds. Preserve authored visual scale.
        part.Size = Vector3.new(math.max(authoredSize.X,.001),math.max(authoredSize.Y,.001),math.max(authoredSize.Z,.001))
    end
    part.DoubleSided = info.doubleSided
    part.CFrame, part.CanCollide = CFrame.new(vector3(info.center)), info.walkable == true
    part.CanTouch = false
    part.Color = Color3.new(1,1,1)
    return part
end

local function model(parent, name)
    local child = parent:FindFirstChild(name)
    if not child then
        child = Instance.new("Model")
        child.Name, child.Parent = name, parent
    end
    return child
end

local function populate(root, meta)
    local isPlaying = runService:IsRunning()
    local textures = {}
    for key, dimensions in meta.images do
        local size = Vector2.new(dimensions[1], dimensions[2])
        local bytes = readBlob(data.Images[key])
        assert(buffer.len(bytes) == size.X * size.Y * 4, "Packed image byte count")
        local image = assert(asset:CreateEditableImage({Size=size}), "Studio exhausted its image allocation")
        image:WritePixelsBuffer(Vector2.zero, size, bytes)
        if isPlaying then
            -- Play builds on the client so EditableImages can drive its local PBR maps.
            textures[key] = Content.fromObject(image)
        else
            textures[key] = bake(image)
            image:Destroy()
        end
        task.wait()
    end
    local groups = {}
    local visualMinimum, visualMaximum
    for index, info in meta.meshes do
        local tile = model(root, info.tile or "Assembly")
        groups[tile] = groups[tile] or {}
        local node = groups[tile][info.node]
        if not node then
            node = Instance.new("Model")
            node.Name, node.Parent = info.node, tile
            groups[tile][info.node] = node
        end
        local part = buildMesh(info, readBlob(data.Geometry[info.key]))
        if info.collisionProxy then
            part.Transparency = 1
            part.CastShadow = false
        end
        if next(info.maps) then
            local surface
            if isPlaying then
                local maps = {}
                for role, key in info.maps do maps[role] = textures[key] end
                surface = asset:CreateSurfaceAppearanceAsync(maps)
            else
                surface = Instance.new("SurfaceAppearance")
                for role, key in info.maps do
                    surface[role .. "Content"] = textures[key]
                end
            end
            surface.Parent = part
        end
        part:SetAttribute("SourceKey", info.key)
        part.Parent = node
        local low, high = part.Position-part.Size/2, part.Position+part.Size/2
        if visualMinimum then
            visualMinimum = Vector3.new(math.min(visualMinimum.X,low.X),math.min(visualMinimum.Y,low.Y),math.min(visualMinimum.Z,low.Z))
            visualMaximum = Vector3.new(math.max(visualMaximum.X,high.X),math.max(visualMaximum.Y,high.Y),math.max(visualMaximum.Z,high.Z))
        else
            visualMinimum,visualMaximum = low,high
        end
        if index%128==0 then
            data:SetAttribute("PreviewMeshesBuilt",index)
        end
        if index%8==0 then task.wait() end
    end

    local lo, hi = vector3(meta.bounds[1]), vector3(meta.bounds[2])
    local center = (lo+hi)/2
    -- All packed parts are axis-aligned before the optional assembly hook.
    -- GetBoundingBox includes simplified collision extents. Compare visual bounds directly.
    local errorStuds = math.max((visualMinimum-lo).Magnitude, (visualMaximum-hi).Magnitude)
    assert(errorStuds < .05, "Preview visual bounds differ by " .. errorStuds .. " studs")
    root:SetAttribute("BoundsErrorStuds", errorStuds)
    local eye = center + Vector3.new(.72,.80,1).Unit * math.max(8, (hi-lo).Magnitude)
    root:SetAttribute("Eye", eye)
    root:SetAttribute("Target", center)
    if not runService:IsRunning() then
        local camera = workspace.CurrentCamera
        camera.FieldOfView = 55
        camera.CFrame = CFrame.lookAt(eye,center)
        camera.Focus = CFrame.new(center)
    end
end

local building = false
function preview.build()
    local previous = workspace:FindFirstChild("Worldblox Preview")
    if previous and previous:GetAttribute("Ready") then
        return "Worldblox preview ready"
    end
    assert(not building, "Worldblox preview is already building")
    building = true
    local root = Instance.new("Model")
    root.Name = "Worldblox Preview"
    -- Studio saves the payload. The generated content belongs to this session.
    root.Archivable = false
    local ok, problem = pcall(function()
        local meta = http:JSONDecode(data.manifest.Value)
        populate(root, meta)
        local after = data:FindFirstChild("AfterBuild")
        if after then require(after)(root) end
    end)
    building = false
    if not ok then
        root:Destroy()
        error(problem)
    end
    root:SetAttribute("Ready", true)
    root.Parent = workspace
    return "Worldblox preview ready"
end

function preview.audit()
    local root = assert(workspace:FindFirstChild("Worldblox Preview"))
    local meta = http:JSONDecode(data.manifest.Value)
    local byKey = {}
    for _, part in root:GetDescendants() do
        if part:IsA("MeshPart") then byKey[part:GetAttribute("SourceKey")] = part end
    end
    local checkedImages, count, faces = {}, 0, 0
    for _, info in meta.meshes do
        local part = assert(byKey[info.key], info.key)
        assert(part.RenderFidelity == Enum.RenderFidelity.Precise)
        local reopened = assert(asset:CreateEditableMeshAsync(part.MeshContent))
        local reopenedFaces = #reopened:GetFaces()
        reopened:Destroy()
        assert(reopenedFaces == info.faces, info.key .. " triangle count")
        faces += reopenedFaces
        count += 1
        for role, key in info.maps do
            if checkedImages[key] then continue end
            local surface = assert(part:FindFirstChildOfClass("SurfaceAppearance"))
            local image = assert(asset:CreateEditableImageAsync(surface[role .. "Content"]))
            local dimensions = meta.images[key]
            assert(image.Size == Vector2.new(dimensions[1],dimensions[2]), role .. " dimensions")
            local pixels = image:ReadPixelsBuffer(Vector2.zero,image.Size)
            local same = buffer.tostring(pixels) == buffer.tostring(readBlob(data.Images[key]))
            checkedImages[key] = {dimensions=dimensions, identical=same}
            image:Destroy()
        end
        task.wait()
    end
    return {parts=count, triangles=faces, boundsErrorStuds=root:GetAttribute("BoundsErrorStuds"), images=checkedImages}
end
return preview
