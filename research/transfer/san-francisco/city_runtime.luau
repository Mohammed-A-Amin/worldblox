-- Native San Francisco city preview. Python supplies geographic observations, tile-local
-- decimetres and a shared color palette. All walking coordinates remain in full-sized studs.
local Assets = game:GetService("AssetService")
local Encoding = game:GetService("EncodingService")
local Http = game:GetService("HttpService")
local Players = game:GetService("Players")
local Run = game:GetService("RunService")
local payload = script.Parent
local city = {}
local meta, world, detail, miniature, water
local waterX,waterZ=nil,nil
local loaded, facadeModels, distant, broken = {}, {}, {}, {}
local current, anchor, originalAnchored, generation, mode = nil, nil, false, 0, "street"
local busy, overviewDone, elapsed = false, false, 0
local v3, zero = Vector3.new, Vector3.zero
local quant = 0.1 / 0.28
local glass = {Color3.fromRGB(70, 93, 109), Color3.fromRGB(99, 123, 137), Color3.fromRGB(59, 78, 88)}
local sill = Color3.fromRGB(204, 196, 176)
local shop = Color3.fromRGB(73, 94, 94)
local collidable = {ground=true, roads=true, buildings=true, parks=true}
local function xyz(a) return v3(a[1],a[2],a[3]) end
local function group(parent,name)
    local folder = Instance.new("Folder")
    folder.Name,folder.Parent = name,parent
    return folder
end
-- Sea level is visual context outside the clipped land survey. Never let the sea floor
-- act as walkable ground or as evidence for a spawn/collision test.
local function waterPanel(parent,size,position)
    local panel=Instance.new("Part")
    panel.Name="Sea level"; panel.Anchored=true; panel.CastShadow=false
    panel.Size=v3(size,.02,size); panel.Position=position
    panel.Color=Color3.fromRGB(76,131,151); panel.Material=Enum.Material.SmoothPlastic
    panel.CanCollide=false; panel.CanQuery=false; panel.CanTouch=false
    panel.Parent=parent
    return panel
end
local function surroundWater(point)
    local size=1800
    local x,z=math.round(point.X/size),math.round(point.Z/size)
    if x==waterX and z==waterZ then return end
    waterX,waterZ=x,z
    water:ClearAllChildren()
    for col=-1,1 do
        for row=-1,1 do waterPanel(water,size,v3((x+col)*size,-1.7,(z+row)*size)) end
    end
end
local function json(node)
    local text
    if node:IsA("StringValue") then
        text=node.Value
    else
        local blocks=node:GetChildren()
        table.sort(blocks,function(a,b) return a.Name<b.Name end)
        local pieces=table.create(#blocks)
        for i,block in blocks do pieces[i]=block.Value end
        text=table.concat(pieces)
    end
    if text:sub(1,2)=="z:" then
        local bytes=Encoding:Base64Decode(buffer.fromstring(text:sub(3)))
        text=buffer.tostring(Encoding:DecompressBuffer(bytes,Enum.CompressionAlgorithm.Zstd))
    end
    return Http:JSONDecode(text)
end
local function decode(s) return Encoding:Base64Decode(buffer.fromstring(s)) end
local function emptyBatch() return {vertices={},faces={},colors={}} end
local function output(parent,name,batch,allowCollision)
    local vertices, faces = batch.vertices, batch.faces
    if #faces == 0 then return end
    local lo,hi = vertices[1],vertices[1]
    for _,v in vertices do lo,hi=lo:Min(v),hi:Max(v) end
    local center = (lo+hi)/2
    local editable = assert(Assets:CreateEditableMesh(), "Studio editable mesh allocation exhausted")
    local ok,part = pcall(function()
        local ids, colors = table.create(#vertices), {}
        for i,v in vertices do ids[i]=editable:AddVertex(v-center) end
        for i=1,#faces,3 do
            local face=editable:AddTriangle(ids[faces[i]],ids[faces[i+1]],ids[faces[i+2]])
            local color=batch.colors[(i+2)/3]
            local id=colors[color]
            if not id then id=editable:AddColor(color,1); colors[color]=id end
            editable:SetFaceColors(face,{id,id,id})
        end
        local result,content=Assets:CreateDataModelContentAsync(Content.fromObject(editable))
        assert(result==Enum.CreateContentResult.Success and content.SourceType==Enum.ContentSourceType.Opaque,tostring(result))
        editable:Destroy()
        local mesh=Assets:CreateMeshPartAsync(content,{
            CollisionFidelity=if allowCollision then Enum.CollisionFidelity.PreciseConvexDecomposition else Enum.CollisionFidelity.Box,
            RenderFidelity=Enum.RenderFidelity.Precise,
        })
        mesh.Color=Color3.new(1,1,1)
        mesh.Size=v3(math.max(.001,hi.X-lo.X),math.max(.001,hi.Y-lo.Y),math.max(.001,hi.Z-lo.Z))
        mesh.Name,mesh.Anchored,mesh.DoubleSided=name,true,true
        mesh.CanCollide,mesh.CanTouch,mesh.CanQuery=allowCollision,false,allowCollision
        mesh.CFrame,mesh.Parent=CFrame.new(center),parent
        return mesh
    end)
    if not ok then
        pcall(function() editable:Destroy() end)
        error(part)
    end
    return part
end
local function loadMesh(mesh,origin,batch,scale,center)
    local vertices,faces = decode(mesh.v),decode(mesh.f)
    local colors = if mesh.c then decode(mesh.c) else nil
    assert(buffer.len(vertices)%6==0 and buffer.len(faces)%6==0,"Bad city mesh buffers")
    local base = #batch.vertices
    for i=0,buffer.len(vertices)-1,6 do
        local localPoint=v3(buffer.readi16(vertices,i),buffer.readi16(vertices,i+2),buffer.readi16(vertices,i+4))*quant
        table.insert(batch.vertices,((origin-center)+localPoint)*scale)
    end
    for i=0,buffer.len(faces)-1,6 do
        for j=0,4,2 do table.insert(batch.faces,base+1+buffer.readu16(faces,i+j)) end
        local index=if colors then buffer.readu8(colors,i/6)+1 else 1
        table.insert(batch.colors,meta.colors[index])
    end
end
local function quad(batch,a,b,c,d,color)
    local i=#batch.vertices
    table.insert(batch.vertices,a); table.insert(batch.vertices,b); table.insert(batch.vertices,c); table.insert(batch.vertices,d)
    for _,n in {1,2,3,1,3,4} do table.insert(batch.faces,i+n) end
    table.insert(batch.colors,color); table.insert(batch.colors,color)
end
local function wallDetail(parent,record)
    local words=decode(record.walls)
    assert(buffer.len(words)%16==0,"Bad city facade strips")
    local origin,batch=xyz(record.origin),emptyBatch()
    local function flush()
        output(parent,"facades",batch,false)
        batch=emptyBatch()
    end
    for i=0,buffer.len(words)-1,16 do
        local a=origin+v3(buffer.readi16(words,i),buffer.readi16(words,i+8),buffer.readi16(words,i+2))*quant
        local b=origin+v3(buffer.readi16(words,i+4),buffer.readi16(words,i+8),buffer.readi16(words,i+6))*quant
        local height=(buffer.readi16(words,i+10)-buffer.readi16(words,i+8))*quant
        local floors,bays=buffer.readu8(words,i+12),buffer.readu8(words,i+13)
        local style,tint=buffer.readu8(words,i+14),buffer.readu8(words,i+15)
        if bays==0 or floors==0 or height<=0 or (b-a).Magnitude<1 then continue end
        local along=(b-a).Unit
        local normal=v3(along.Z,0,-along.X)
        local pitch,story=(b-a).Magnitude/bays,height/floors
        local pane=glass[1+tint%#glass]
        for floor=0,floors-1 do
            for bay=0,bays-1 do
                local retail=style==2 and floor==0
                local width=pitch*(if retail then .83 elseif style==3 then .66 else .49)
                local low=story*(floor+(if retail then .06 else .24))
                local high=story*(floor+.81)
                local mid=a+along*pitch*(bay+.5)+normal*.17
                local left,right=mid-along*width/2,mid+along*width/2
                local down,up=v3(0,low,0),v3(0,high,0)
                if style==1 and floor>0 then
                    local cheek=along*width*.17
                    local project=normal*math.min(2.1,width*.22)
                    local l,r=left+cheek+project,right-cheek+project
                    quad(batch,left+down,l+down,l+up,left+up,pane)
                    quad(batch,r+down,right+down,right+up,r+up,pane)
                    quad(batch,left+up,l+up,r+up,right+up,sill)
                    left,right=l,r
                end
                quad(batch,left+down,right+down,right+up,left+up,if retail then shop else pane)
                if style~=3 and style~=0 then
                    local lip=normal*.13
                    quad(batch,left+down+lip,right+down+lip,right+down+lip+v3(0,.28,0),left+down+lip+v3(0,.28,0),sill)
                end
                if #batch.faces>=18000 then flush(); task.wait() end
            end
        end
    end
    flush()
end
local function tileDoc(id)
    local value=payload.Tiles:FindFirstChild(id)
    assert(value,"Missing city tile "..id)
    return json(value)
end
local function loadTile(id,facades)
    local key=(if facades then "facades/" else "tile/")..id
    if broken[key] then return end
    local models=if facades then facadeModels else loaded
    if models[id] then return end
    local node=group(nil,key)
    local ok,problem=pcall(function()
        local record=tileDoc(id)
        if facades then
            if record.walls then wallDetail(node,record) end
        else
            for _,mesh in record.meshes do
                local batch=emptyBatch()
                loadMesh(mesh,xyz(record.origin),batch,1,zero)
                output(node,mesh.kind,batch,collidable[mesh.kind]==true)
            end
        end
    end)
    if not ok then
        node:Destroy(); broken[key]=tostring(problem); world:SetAttribute("LastTileError",key.." "..tostring(problem)); warn("WORLDBLOX_CITY_TILE_ERROR "..key.." "..tostring(problem))
        return
    end
    node:SetAttribute("TileId",id); node.Parent=detail; models[id]=node
end
local function loadSurrounding(tile)
    if distant[tile.id] then return end
    local source=payload.Overview:FindFirstChild(tile.id)
    if not source then return end
    local doc=json(source)
    local groupNode=group(nil,"Distant/"..tile.id)
    local batch=emptyBatch()
    for _,mesh in doc.meshes do
        -- Stay below the same EditableMesh face limit used by the compiler.
        if #batch.faces/3+#mesh.f*.75/6>17000 or #batch.vertices>38000 then
            output(groupNode,"District silhouette",batch,false)
            batch=emptyBatch()
        end
        loadMesh(mesh,xyz(doc.origin),batch,1,zero)
    end
    output(groupNode,"District silhouette",batch,false)
    groupNode.Parent=detail; distant[tile.id]=groupNode
end
local function nearest(point)
    local best,minimum=nil,math.huge
    for _,tile in meta.tiles do
        local dx,dz=tile.center[1]-point.X,tile.center[2]-point.Z
        local d=dx*dx+dz*dz
        if d<minimum then minimum,best=d,tile end
    end
    return best
end
local function updateTiles(position,epoch)
    surroundWater(position)
    local selected,near,skin,background,far={}, {}, {}, {}, {}
    local nearestTile=nearest(position)
    local width=meta.tileSizeStuds
    for _,tile in meta.tiles do
        local distance=v3(tile.center[1]-position.X,0,tile.center[2]-position.Z).Magnitude
        if distance<=width*1.55 or tile==nearestTile then
            near[tile.id]=true
            skin[tile.id]=(distance<=width*.79 or tile==nearestTile)
            table.insert(selected,{tile=tile,d=distance})
        elseif distance<=width*5.8 then
            far[tile.id]=true; table.insert(background,{tile=tile,d=distance})
        end
    end
    table.sort(selected,function(a,b) return a.d<b.d end)
    for id,n in loaded do if not near[id] then n:Destroy(); loaded[id]=nil end end
    for id,n in facadeModels do if not skin[id] then n:Destroy(); facadeModels[id]=nil end end
    for id,n in distant do if not far[id] then n:Destroy(); distant[id]=nil end end
    local function obsolete() return generation~=epoch or mode~="street" end
    for _,item in selected do
        if obsolete() then return end
        loadTile(item.tile.id,false)
    end
    for _,item in selected do
        if obsolete() then return end
        if skin[item.tile.id] then loadTile(item.tile.id,true) end
    end
    -- A skyline and distant hills should still be visible from the walking route.
    -- Limit each pass so that approaching a new block always takes precedence.
    table.sort(background,function(a,b) return a.d<b.d end)
    local built=0
    for _,item in background do
        if obsolete() then return end
        if not distant[item.tile.id] and payload.Overview:FindFirstChild(item.tile.id) then
            loadSurrounding(item.tile); built+=1
            if built>=6 then break end
        end
    end
    local count,facadeCount,backgroundCount=0,0,0
    for _ in distant do backgroundCount+=1 end
    world:SetAttribute("SurroundingTiles",backgroundCount)
    for _ in loaded do count+=1 end
    for _ in facadeModels do facadeCount+=1 end
    world:SetAttribute("LoadedTiles",count); world:SetAttribute("FacadeTiles",facadeCount)
end
local function overview()
    if overviewDone then return end
    local bounds=meta.bounds
    local center=v3((bounds[1]+bounds[3])/2,0,(bounds[2]+bounds[4])/2)
    local scale=meta.overviewScale or math.min(1,2200/math.max(bounds[3]-bounds[1],bounds[4]-bounds[2]))
    local batch=emptyBatch()
    local items=payload.Overview:GetChildren()
    table.sort(items,function(a,b) return a.Name<b.Name end)
    for i,item in items do
        local doc=json(item)
        for _,mesh in doc.meshes do
            local tris=math.floor(#mesh.f*.75/6)
            if #batch.faces/3+tris>17000 or #batch.vertices>38000 then output(miniature,"Overview",batch,false); batch=emptyBatch() end
            loadMesh(mesh,xyz(doc.origin),batch,scale,center)
        end
        if i%8==0 then task.wait() end
    end
    output(miniature,"Overview",batch,false)
    -- Panel size stays within Roblox's maximum BasePart dimensions.
    local cell=1450
    for x=-1,1 do for z=-1,1 do waterPanel(miniature,cell,v3(x*cell,-2,z*cell)) end end
    miniature:SetAttribute("Scale",scale)
    overviewDone=true
end
local function cameraForStreet(point,look)
    local camera=workspace.CurrentCamera
    if not camera then return end
    local player=Players.LocalPlayer
    local humanoid=player and player.Character and player.Character:FindFirstChildOfClass("Humanoid")
    if humanoid then
        local heading=if look then xyz(look) else v3(-.50,0,-.86)
        local direction=v3(heading.X,0,heading.Z)
        if direction.Magnitude<.001 then direction=v3(0,0,-1) end
        local target=point+v3(0,5.4,0)
        camera.CameraSubject=humanoid; camera.CameraType=Enum.CameraType.Custom; camera.FieldOfView=70
        camera.CFrame=CFrame.lookAt(target-direction.Unit*11+v3(0,2.4,0),target)
        camera.Focus=CFrame.new(target)
    else
        camera.CameraType=Enum.CameraType.Scriptable
        local eye=point+v3(-34,28,42)
        camera.CFrame=CFrame.lookAt(eye,point+v3(0,8,0))
        camera.Focus=CFrame.new(point)
    end
end
local function releaseAnchor()
    if anchor and anchor.Parent then anchor.Anchored=originalAnchored end
    anchor=nil
end
local function holdCharacter()
    local p=Players.LocalPlayer
    local root=p and p.Character and p.Character:FindFirstChild("HumanoidRootPart")
    if root and root~=anchor then releaseAnchor(); anchor=root; originalAnchored=root.Anchored; root.Anchored=true end
end
local function playerPoint()
    local p=Players.LocalPlayer
    local root=p and p.Character and p.Character:FindFirstChild("HumanoidRootPart")
    return if root then root.Position else current
end
function city.goTo(location,look)
    -- Studio's command bar runs modules in another Luau context. Route its request
    -- to the live session that owns the avatar and tile streaming state.
    if not world then
        local live=assert(workspace:FindFirstChild("Worldblox City"),"Start the city first")
        return live.Navigate:Invoke("street",location,look)
    end
    local p=if typeof(location)=="Vector3" then location else xyz(location)
    generation+=1
    local epoch=generation
    current,mode=p,"street"
    holdCharacter()
    if miniature then miniature.Parent=nil end
    detail.Parent=world
    local tile=nearest(p)
    if not tile then return false end
    -- Wait for any old worker before loading a newly selected destination.
    while busy do task.wait(); if generation~=epoch then return false end end
    busy=true
    loadTile(tile.id,false)
    busy=false
    if generation~=epoch then return false end
    local terrain={}
    if loaded[tile.id] then
        for _,part in loaded[tile.id]:GetChildren() do
            if part.Name=="ground" or part.Name=="roads" or part.Name=="parks" then table.insert(terrain,part) end
        end
    end
    local params=RaycastParams.new()
    params.FilterType=Enum.RaycastFilterType.Include; params.FilterDescendantsInstances=terrain; params.RespectCanCollide=true
    local hit=workspace:Raycast(p+v3(0,140,0),v3(0,-360,0),params)
    if hit then p=v3(p.X,hit.Position.Y,p.Z) end
    if not hit and Players.LocalPlayer then
        world:SetAttribute("Ready",false)
        world:SetAttribute("SpawnError","No walkable surface at destination")
        warn("WORLDBLOX_CITY_SPAWN_MISS",tile.id,p)
        return false
    end
    if anchor and anchor.Parent then
        anchor.CFrame=CFrame.new(p+v3(0,5,0)); anchor.AssemblyLinearVelocity=zero
    end
    releaseAnchor()
    current=p; cameraForStreet(p,look or meta.spawnLook)
    world:SetAttribute("Mode",mode); world:SetAttribute("Ready",loaded[tile.id]~=nil)
    world:SetAttribute("ActiveTile",tile.id); world:SetAttribute("SpawnRayHit",hit~=nil)
    world:SetAttribute("SpawnError",nil); world:SetAttribute("LastDestination",p)
    warn("WORLDBLOX_CITY_DESTINATION",tile.id,p,hit and hit.Instance.Name)
    return loaded[tile.id]~=nil
end
function city.showOverview(scope)
    if not world then
        local live=assert(workspace:FindFirstChild("Worldblox City"),"Start the city first")
        return live.Navigate:Invoke("overview",scope)
    end
    generation+=1
    local epoch=generation
    mode="overview"; holdCharacter()
    while busy do task.wait(); if epoch~=generation then return end end
    busy=true
    local ok,err=pcall(overview)
    busy=false
    if not ok then warn("WORLDBLOX_CITY_OVERVIEW_ERROR",err); error(err) end
    if epoch~=generation then return end
    detail.Parent=nil; miniature.Parent=world
    local camera=workspace.CurrentCamera
    local scale=miniature:GetAttribute("Scale")
    local all=meta.bounds
    local b=if scope=="county" then all else meta.mainlandBounds or all
    local target=v3((b[1]+b[3]-all[1]-all[3])/2,0,(b[2]+b[4]-all[2]-all[4])/2)*scale
    local width=math.max(b[3]-b[1],b[4]-b[2])*scale
    if camera then
        camera.CameraType=Enum.CameraType.Scriptable; camera.FieldOfView=53
        local aspect=camera.ViewportSize.X/math.max(camera.ViewportSize.Y,1)
        local distance=math.max(width,(b[3]-b[1])*scale/math.max(.35,aspect))*1.15
        camera.CFrame=CFrame.lookAt(target+v3(0,distance,distance*.33),target)
        camera.Focus=CFrame.new(target)
    end
    world:SetAttribute("Mode",mode); world:SetAttribute("Ready",true)
    warn("WORLDBLOX_CITY_OVERVIEW_READY",#miniature:GetChildren(),scale)
end
local function navigation(player)
    local gui=Instance.new("ScreenGui"); gui.Name="Worldblox City Travel"; gui.ResetOnSpawn=false
    local frame=Instance.new("Frame"); frame.Position=UDim2.new(0,12,1,-49); frame.Size=UDim2.fromOffset(256,32)
    frame.BackgroundTransparency=1; frame.Parent=gui
    local open=false
    local menu=Instance.new("ScrollingFrame"); menu.Position=UDim2.fromOffset(0,-211); menu.Size=UDim2.fromOffset(256,210)
    menu.BackgroundColor3=Color3.fromRGB(36,42,46); menu.BackgroundTransparency=.07; menu.BorderSizePixel=0
    menu.ScrollBarThickness=5; menu.Visible=false; menu.Parent=frame
    local function button(text,y,parent,action)
        local b=Instance.new("TextButton"); b.Position=UDim2.fromOffset(0,y); b.Size=UDim2.new(1,0,0,30)
        b.Text=text; b.TextColor3=Color3.fromRGB(245,246,246); b.BackgroundColor3=Color3.fromRGB(39,46,51)
        b.BorderSizePixel=0; b.Font=Enum.Font.GothamMedium; b.TextSize=14; b.Parent=parent
        b.Activated:Connect(action); return b
    end
    button("Explore San Francisco  ▾",0,frame,function() open=not open; menu.Visible=open end)
    local function choose(action) return function() open=false; menu.Visible=false; action() end end
    button("San Francisco overview",0,menu,choose(function() city.showOverview("mainland") end))
    button("County and offshore islands",31,menu,choose(function() city.showOverview("county") end))
    for i,bookmark in meta.bookmarks do
        button(bookmark.name,(i+1)*31,menu,choose(function() city.goTo(bookmark.position,bookmark.look) end))
    end
    menu.CanvasSize=UDim2.fromOffset(0,(#meta.bookmarks+2)*31)
    gui.Parent=player:WaitForChild("PlayerGui")
end
function city.start()
    local existing=workspace:FindFirstChild("Worldblox City")
    if existing then return existing end
    meta=json(payload.manifest)
    assert(meta.version==1,"Unsupported Worldblox city schema")
    quant=.1/meta.metersPerStud
    meta.colors={}
    for i,c in meta.palette do meta.colors[i]=Color3.fromRGB(c[1],c[2],c[3]) end
    world=group(workspace,"Worldblox City"); world.Archivable=false
    local navigationRequest=Instance.new("BindableFunction")
    navigationRequest.Name="Navigate"
    navigationRequest.OnInvoke=function(action,position,look)
        if action=="street" then return city.goTo(position,look) end
        if action=="overview" then city.showOverview(position); return true end
        error("Unknown city navigation action")
    end
    navigationRequest.Parent=world
    detail=group(world,"Street detail"); water=group(detail,"Water"); miniature=group(nil,"City overview")
    world:SetAttribute("AvailableTiles",#meta.tiles)
    local player=Players.LocalPlayer
    if player then
        navigation(player)
        player.CharacterAdded:Connect(function(ch)
            ch:WaitForChild("HumanoidRootPart")
            if mode=="street" then city.goTo(current or meta.spawn) else holdCharacter() end
        end)
        if not player.Character then player.CharacterAdded:Wait() end
        if player.Character then player.Character:WaitForChild("HumanoidRootPart") end
    end
    city.goTo(meta.spawn)
    Run.Heartbeat:Connect(function(dt)
        elapsed+=dt
        if elapsed<.7 or busy or mode~="street" or anchor then return end
        elapsed=0; busy=true
        local ok,err=pcall(updateTiles,playerPoint() or current,generation)
        busy=false
        if not ok then world:SetAttribute("LastTileError",tostring(err)); warn("WORLDBLOX_CITY_STREAM_ERROR",err) end
    end)
    return world
end
return city
