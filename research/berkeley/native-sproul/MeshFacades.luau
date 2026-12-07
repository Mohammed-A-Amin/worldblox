-- Rebuild four shared UV-mapped assets from the buffers packed in this place.
local service = game:GetService("AssetService")
local encoding = game:GetService("EncodingService")
local assets = script.Parent.FacadeAssets
local V, CF = Vector3.new, CFrame.new
local metadata = require(assets.Metadata)
local renderer = {}

local function bytes(asset)
	local chunks = asset:GetChildren()
	table.sort(chunks, function(a,b) return a.Name < b.Name end)
	local values = {}
	for i,chunk in chunks do values[i] = chunk.Value end
	return encoding:Base64Decode(buffer.fromstring(table.concat(values)))
end

local function bake(object)
	local status, content = service:CreateDataModelContentAsync(Content.fromObject(object))
	assert(status == Enum.CreateContentResult.Success, tostring(status))
	object:Destroy()
	return content
end

local function imageContent(asset)
	local size = Vector2.new(metadata.images[asset.Name].Width,metadata.images[asset.Name].Height)
	local image = assert(service:CreateEditableImage({Size=size}), "Texture memory unavailable")
	image:WritePixelsBuffer(Vector2.zero,size,bytes(asset))
	return bake(image)
end

local function vector(data, offset)
	return V(buffer.readf32(data,offset),buffer.readf32(data,offset+4),buffer.readf32(data,offset+8))
end

local function meshTemplate(asset, atlas)
	local data = bytes(asset)
	local mesh = assert(service:CreateEditableMesh(), "Mesh memory unavailable")
	local vertices,normals,uvs = {},{},{}
	local n = metadata.meshes[asset.Name].Vertices
	for i=0,n-1 do
		local o = i*36
		vertices[i] = mesh:AddVertex(vector(data,o))
		normals[i] = mesh:AddNormal(vector(data,o+12))
		uvs[i] = mesh:AddUV(Vector2.new(buffer.readf32(data,o+24),buffer.readf32(data,o+28)))
	end
	for off=n*36,buffer.len(data)-12,12 do
		local a,b,c=buffer.readu32(data,off),buffer.readu32(data,off+4),buffer.readu32(data,off+8)
		local face=mesh:AddTriangle(vertices[a],vertices[b],vertices[c])
		mesh:SetFaceUVs(face,{uvs[a],uvs[b],uvs[c]})
		mesh:SetFaceNormals(face,{normals[a],normals[b],normals[c]})
	end
	local part=service:CreateMeshPartAsync(bake(mesh),{CollisionFidelity=Enum.CollisionFidelity.Box})
	part.TextureContent=atlas
	part.Anchored=true
	part.CanCollide=false
	part.CanQuery=false
	part.CanTouch=false
	part.Color=Color3.new(1,1,1)
	part.DoubleSided=true
	part.Name=asset.Name
	return part
end

local function hide(part)
	-- In Edit mode this property is local and the original remains usable on disk.
	if game:GetService("RunService"):IsRunning() then part.Transparency=1 else part.LocalTransparencyModifier=1 end
end

local function place(template,origin,parent,delta,xscale)
	local mesh=template:Clone()
	mesh.Size=V(mesh.Size.X*xscale,mesh.Size.Y,mesh.Size.Z)
	mesh.CFrame=origin*CF(delta.X*xscale,delta.Y,delta.Z)
	mesh.Parent=parent
end

function renderer.build()
	local buildings=workspace:FindFirstChild("Berkeley Buildings")
	if not buildings then return end
	local already=buildings:FindFirstChild("FacadeRenderReady")
	if already then return end
	local images,kit,centers={},{},{}
	for _,asset in assets.Images:GetChildren() do images[asset.Name]=imageContent(asset) end
	for _,asset in assets.Meshes:GetChildren() do
		kit[asset.Name]=meshTemplate(asset,images.joinery)
		centers[asset.Name]=V(metadata.meshes[asset.Name].X,metadata.meshes[asset.Name].Y,metadata.meshes[asset.Name].Z)
	end
	for _,building in buildings:GetChildren() do
		local style=building:GetAttribute("FacadeKit")
		if not style then continue end
		local live=Instance.new("Folder")
		live.Name="Textured facade"
		live.Archivable=false
		live.Parent=building
		for _,obj in building:GetChildren() do
			if obj:IsA("Model") and (obj.Name=="Entry" or obj.Name=="SashWindow") then
				local template=obj.Name=="Entry" and "Entry" or (style=="Classical" and "Fanlight" or "Sash")
				place(kit[template],obj:GetPivot(),live,centers[template],1)
				for _,child in obj:GetDescendants() do if child:IsA("BasePart") then hide(child) end end
			elseif obj.Name=="Wall" and obj:IsA("BasePart") then
				local skin=Instance.new("Texture")
				skin.Archivable=false
				skin.Name="Coursed masonry"
				skin.Face=Enum.NormalId.Front
				skin.StudsPerTileU=style=="Workshop" and 4.8 or 11
				skin.StudsPerTileV=style=="Workshop" and 3.6 or 7.2
				skin.OffsetStudsV=-(obj.Position.Y+obj.Size.Y/2)
				skin.ColorMapContent=images[style]
				skin.Color3=Color3.fromRGB(255,253,246):Lerp(obj.Color,.20)
				skin.Parent=obj
			elseif obj.Name=="Cornice" and obj:IsA("BasePart") then
				local count=math.max(1,math.floor(obj.Size.X/4+.5))
				local span=obj.Size.X/count
				for i=1,count do
					local cf=obj.CFrame*CF((i-.5)*span-obj.Size.X/2,0,-.40)
					place(kit.Cornice,cf,live,centers.Cornice,span/4)
				end
				hide(obj)
			elseif obj.Name=="Facade relief" then
				for _,child in obj:GetDescendants() do if child:IsA("BasePart") then hide(child) end end
			end
		end
		task.wait()
	end
	for _,mesh in kit do mesh:Destroy() end
	local done=Instance.new("Folder")
	done.Name="FacadeRenderReady"
	done.Archivable=false
	done.Parent=buildings
end
return renderer
