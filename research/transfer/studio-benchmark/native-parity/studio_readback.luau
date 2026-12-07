local http = game:GetService("HttpService")
local asset = game:GetService("AssetService")
local encoding = game:GetService("EncodingService")
local data = assert(game:GetService("ReplicatedStorage"):FindFirstChild("WorldbloxPreview"))
print("WORLDBLOX_READBACK_BEGIN")
local meta = http:JSONDecode(data.manifest.Value)
require(data.Build).build()
local root = assert(workspace:FindFirstChild("Worldblox Preview"))
assert(root:GetAttribute("Ready"))
local parts, count, collisionCount, tiles = {}, 0, 0, 0
for _, part in root.Assembly:GetDescendants() do
    if part:IsA("MeshPart") then
        local key = part:GetAttribute("SourceKey")
        assert(key and not parts[key])
        parts[key] = part
        count += 1
        collisionCount += if part.CanCollide then 1 else 0
    elseif part:IsA("Model") and part.Name:match("^r%d+_c%d+_ground$") then
        tiles += 1
    end
end
local recipe = http:JSONDecode(data.LocalFacadePlacements.Value)
local expectedModules = #recipe.modules
for _, batch in data.FacadeBatches:GetChildren() do
    expectedModules += #http:JSONDecode(batch.Value)
end
assert(root:GetAttribute("ModuleCount") == expectedModules)
local measurements, expectedParts, walkable = {}, 0, 0
for _, info in meta.meshes do
    if info.node:sub(1,4) ~= "Kit-" then
        expectedParts += 1
        local part = assert(parts[info.key], info.key)
        assert(part.CanCollide == (info.walkable == true), info.key .. " collision")
        if info.walkable then walkable += 1 end
        local kind = if info.node:match("_ground$") then "ground" elseif info.node:match("_building%-roof%-finish$") then "roof" elseif info.node:match("_building%-wall%-finish$") then "wall" else nil
        if kind and not measurements[kind] then
            local editable = assert(asset:CreateEditableMeshAsync(part.MeshContent))
            local faces = #editable:GetFaces()
            editable:Destroy()
            assert(faces == info.faces)
            local observed = {node = info.node, triangles = faces}
            if kind == "ground" then
                local key = assert(info.maps.ColorMap)
                local image = assert(asset:CreateEditableImageAsync(part.SurfaceAppearance.ColorMapContent))
                local dimensions = meta.images[key]
                assert(image.Size == Vector2.new(dimensions[1], dimensions[2]))
                local chunks = data.Images[key]:GetChildren()
                table.sort(chunks,function(a,b) return a.Name < b.Name end)
                local encoded = {}
                for i, chunk in chunks do encoded[i] = chunk.Value end
                local expected = encoding:Base64Decode(buffer.fromstring(table.concat(encoded)))
                local actual = image:ReadPixelsBuffer(Vector2.zero, image.Size)
                image:Destroy()
                assert(buffer.tostring(actual) == buffer.tostring(expected))
                observed.imageDimensions = dimensions
                observed.pixelsExact = true
            end
            measurements[kind] = observed
        end
    end
end
assert(count == expectedParts and collisionCount == walkable)
assert(measurements.ground and measurements.wall and measurements.roof)
local raycast = RaycastParams.new()
raycast.FilterType = Enum.RaycastFilterType.Include
raycast.FilterDescendantsInstances = {root.Assembly}
raycast.RespectCanCollide = true
local plaza = {
    {name = "Sproul Plaza", eye = Vector3.new(-710.433,91.580,212.025)},
    {name = "Hearst and Giannini", eye = Vector3.new(-1777.495,88.523,-786.519)},
    {name = "Telegraph and Bancroft", eye = Vector3.new(-72.459,100.919,1158.063)},
}
local hits = {}
for _, probe in plaza do
    local hit = assert(workspace:Raycast(probe.eye + Vector3.new(0,20,0), Vector3.new(0,-100,0), raycast),probe.name)
    hits[probe.name] = {node = hit.Instance.Parent.Name, y = hit.Position.Y}
end
print("WORLDBLOX_READBACK_JSON " .. http:JSONEncode({
    assemblyMeshParts = count, collidableMeshParts = collisionCount, samples = measurements,
    moduleCount = expectedModules, terrainTiles = tiles, boundsErrorStuds = root:GetAttribute("BoundsErrorStuds"),
    collisionProbes = hits,
}))
