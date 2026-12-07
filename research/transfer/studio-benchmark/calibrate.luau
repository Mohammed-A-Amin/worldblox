-- Run only in a benchmark capture place. The plates are outside both mapped blocks.
local terrain = workspace.Terrain
local ray = RaycastParams.new()
ray.FilterType = Enum.RaycastFilterType.Include
ray.FilterDescendantsInstances = {terrain}
local results = {}
for _, offset in {0, 2} do
    local plates = {}
    for expected = -3, 8 do
        local x = 1300 + (expected + 3)*28
        local region = Region3.new(Vector3.new(x,-12,1200), Vector3.new(x+20,16,1220))
        local materials, occupancy = {}, {}
        for i=1,5 do
            materials[i], occupancy[i] = {}, {}
            for j=1,7 do
                materials[i][j], occupancy[i][j] = {}, {}
                for k=1,5 do
                    local y = -12+(j-1)*4
                    local amount = math.clamp((expected-(y+offset))/4, 0, 1)
                    materials[i][j][k] = if amount > 0 then Enum.Material.Ground else Enum.Material.Air
                    occupancy[i][j][k] = amount
                end
            end
        end
        terrain:WriteVoxels(region, 4, materials, occupancy)
        table.insert(plates, {expected=expected, x=x, region=region})
    end
    task.wait(.5)
    for _, plate in plates do
        local hit = workspace:Raycast(Vector3.new(plate.x+10,100,1210), Vector3.new(0,-200,0), ray)
        table.insert(results, {offset=offset, expected=plate.expected, actual=hit and hit.Position.Y})
        terrain:FillRegion(plate.region, 4, Enum.Material.Air)
    end
end
return game:GetService("HttpService"):JSONEncode(results)
