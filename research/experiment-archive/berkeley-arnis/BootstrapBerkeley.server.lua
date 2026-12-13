local HttpService = game:GetService("HttpService")
local ImportService = require(script.Parent.ImportService)
local ManifestLoader = require(script.Parent.ImportService.ManifestLoader)

local manifest = ManifestLoader.LoadNamedShardedSample("BerkeleyManifestIndex")
assert(#manifest.chunks == 437, "Expected the complete 437-chunk Berkeley manifest")
local stats = ImportService.ImportManifest(manifest, {
    worldRootName = "GeneratedWorld_Berkeley",
    clearFirst = true,
    nonBlocking = true,
    frameBudgetSeconds = 1 / 90,

})
print("[BerkeleyArnis] " .. HttpService:JSONEncode(stats))
workspace:SetAttribute("BerkeleyArnisReady", true)
