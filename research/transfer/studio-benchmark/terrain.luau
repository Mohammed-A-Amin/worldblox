local http=game:GetService("HttpService")
local payload=script.Parent
local recipe=http:JSONDecode(payload.BenchmarkNative.Value)
local terrain=workspace.Terrain
local samples=recipe.terrain
local V=Vector3.new
local materials={}
for key, style in samples.materials do
    -- The WorldCover wetland class uses sand tinted to its shared swatch.
    local material=Enum.Material[style[1]=="Marsh" and "Sand" or style[1]]
    materials[tonumber(key) or key]=material
    if material==Enum.Material.Water then
        terrain.WaterColor=Color3.fromRGB(table.unpack(style[2]))
    else
        terrain:SetMaterialColor(material,Color3.fromRGB(table.unpack(style[2])))
    end
end
local nx,nz=#samples.heights,#samples.heights[1]
for first=1,nx,12 do
    local stop=math.min(nx,first+11)
    local materials3,occupancies={},{}
    for x=first,stop do
        local my,oy={},{}
        materials3[x-first+1],occupancies[x-first+1]=my,oy
        for y=samples.bottom,samples.top-4,4 do
            local mz,oz={},{}
            local index=(y-samples.bottom)/4+1
            my[index],oy[index]=mz,oz
            for z=1,nz do
                local height=samples.heights[x][z]/100
                -- Terrain stores this scalar at the voxel center. See the flat-plate receipt.
                local amount=math.clamp((height-(y+2))/4,0,1)
                local surface=materials[samples.cover[x][z]] or Enum.Material.Ground
                if amount==0 then
                    mz[z]=Enum.Material.Air
                elseif y+8<height then
                    mz[z]=Enum.Material.Ground
                else
                    mz[z]=surface
                end
                oz[z]=amount
            end
        end
    end
    terrain:WriteVoxels(Region3.new(V(samples.x+(first-1)*4,samples.bottom,samples.z),
        V(samples.x+stop*4,samples.top,samples.z+nz*4)),4,materials3,occupancies)
    task.wait()
end

local assembly=root.Assembly
local templates={}
for _, kit in {"Sash","Fanlight","Entry","Cornice"} do
    local container=assembly:FindFirstChild("Kit-"..kit)
    templates[kit]=container:FindFirstChildWhichIsA("MeshPart")
    templates[kit].Parent=nil
    container:Destroy()
end
local modules=Instance.new("Model")
modules.Name="Facade modules"
modules.Parent=root
for index, item in recipe.placements do
    local asset=templates[item.kit]
    local part=asset:Clone()
    local x,z=table.unpack(item.along)
    local width=item.widthScale or 1
    local center=asset.Position
    part.Name=item.id
    part:SetAttribute("Kit",item.kit)
    part.Size=V(asset.Size.X*width,asset.Size.Y,asset.Size.Z)
    part.CFrame=CFrame.fromMatrix(V(table.unpack(item.xyz))/.28,V(x,0,z),V(0,1,0),V(-z,0,x))
        * CFrame.new(center.X*width,center.Y,center.Z)
    part.Parent=modules
    if index%96==0 then task.wait() end
end
for _, asset in templates do asset:Destroy() end
