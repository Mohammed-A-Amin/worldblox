local HttpService = game:GetService("HttpService")
local ImportService = require(script.Parent.ImportService)
local ManifestLoader = require(script.Parent.ImportService.ManifestLoader)

local manifest = ManifestLoader.LoadNamedShardedSample("BerkeleyManifestIndex")
assert(#manifest.chunks == 437, "Expected the complete 437-chunk Berkeley manifest")
local textures = game:GetService("ServerStorage").SampleData.BerkeleyTerrainTextures
local readyTextures = 0
for _, chunk in manifest.chunks do
    local name = "Texture_" .. chunk.id:gsub("-", "neg")
    if textures:FindFirstChild(name) then
        chunk.terrainTextureModule = name
        chunk.terrainTextureFolder = textures.Name
        readyTextures += 1
    end
end
assert(readyTextures == #manifest.chunks, "Expected an aerial overlay for every chunk")
print("[BerkeleyAerial] Packaged textures", readyTextures)
local stock = require(script.Parent.ImportService.Builders.StockTerrainOverlayProbe)
local chunk
for _, candidate in manifest.chunks do
    if candidate.id == "0_0" then
        chunk = candidate
        break
    end
end
assert(chunk and chunk.id == "0_0")
local test = Instance.new("Folder")
local rgba = require(textures:FindFirstChild(chunk.terrainTextureModule))
assert(#rgba == 512 * 512 * 4)
local plan = stock.PrepareChunk(chunk)
local overlayOK, overlayResult = pcall(stock.BuildSatelliteOverlay, test, chunk, plan, buffer.fromstring(rgba))
print("[BerkeleyAerial] Stock overlay probe", overlayOK, overlayResult)
test:ClearAllChildren()
local meshChunk = table.clone(chunk)
meshChunk.terrain = table.clone(chunk.terrain)
meshChunk.terrain.terrainMesh = require(textures.Parent.BerkeleyMeshProbe)
local meshOK, meshResult = pcall(stock.BuildPrecomputedMesh, test, meshChunk)
print("[BerkeleyAerial] Stock max terrain mesh probe", meshOK, meshResult)
test:Destroy()

local stats = ImportService.ImportManifest(manifest, {
    worldRootName = "GeneratedWorld_Berkeley",
    clearFirst = true,
    nonBlocking = true,
    frameBudgetSeconds = 1 / 90,

})
print("[BerkeleyArnis] " .. HttpService:JSONEncode(stats))
print("[BerkeleyAerial] Active overlays", #game:GetService("CollectionService"):GetTagged("ArnisTerrainSatelliteOverlay"))
workspace:SetAttribute("BerkeleyArnisReady", true)
