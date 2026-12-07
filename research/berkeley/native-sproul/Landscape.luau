local data=require(script.Parent.Map)
local Landscape={}
local V,CF,C=Vector3.new,CFrame.new,Color3.fromRGB
local terrain=workspace.Terrain
local materials={G=Enum.Material.Grass,P=Enum.Material.Pavement,A=Enum.Material.Asphalt,W=Enum.Material.Water}
local function terrainBlock()
	local nx,nz=#data.heights[1],#data.heights
	local bottom,ceiling=-12,68
	terrain:SetMaterialColor(materials.G,C(110,138,75))
	terrain:SetMaterialColor(materials.P,C(177,158,137))
	terrain.WaterColor=C(62,113,111)
	for start=1,nx,12 do
		local stop=math.min(nx,start+11)
		local cells,occ={},{}
		for x=start,stop do
			local mi,oi={},{}
			cells[x-start+1],occ[x-start+1]=mi,oi
			for y=bottom,ceiling-4,4 do
				local mz,oz={},{}
				local iy=(y-bottom)/4+1
				mi[iy],oi[iy]=mz,oz
				for z=1,nz do
					local top=data.heights[z][x]/10
					local char=data.material[z]:sub(x,x)
					local material=materials[char]
					local fraction=math.clamp((top-y)/4,0,1)
					if fraction==0 then material=Enum.Material.Air
					elseif y+4<top-4 then material=Enum.Material.Ground end
					mz[z],oz[z]=material,fraction
				end
			end
		end
		terrain:WriteVoxels(Region3.new(V((start-1)*4,bottom,0),V(stop*4,ceiling,nz*4)),4,cells,occ)
	end
end
local function part(parent,name,size,cf,color,mat,shape)
	local p=Instance.new("Part")
	p.Name,p.Size,p.CFrame,p.Anchored,p.Color,p.Material=name,size,cf,true,color,mat
	p.TopSurface,p.BottomSurface=Enum.SurfaceType.Smooth,Enum.SurfaceType.Smooth
	if shape then p.Shape=shape end
	p.Parent=parent
	return p
end
local function tree(model,base,rng)
	local height=rng:NextNumber(15,30)
	local radius=rng:NextNumber(8,14)
	part(model,"Trunk",V(height,2.2,2.2),base*CF(0,height/2-1,0)*CFrame.Angles(0,0,math.pi/2),C(93,74,51),Enum.Material.Wood,Enum.PartType.Cylinder)
	local phase=rng:NextNumber(0,math.pi*2)
	for i=1,5 do
		local a=phase+i*math.pi/2
		local offset=i==5 and V(0,height+radius*.26,0) or V(math.cos(a)*radius*.48,height,math.sin(a)*radius*.48)
		local shade=rng:NextNumber()
		local p=part(model,"Crown",V(radius*1.5,radius*1.1,radius*1.4),base*CF(offset),C(57,91,59):Lerp(C(111,137,72),shade),Enum.Material.Grass,Enum.PartType.Ball)
		p.CanCollide=false
	end
end
function Landscape.build()
	terrainBlock()
	local old=workspace:FindFirstChild("Berkeley Landscape")
	if old then old:Destroy() end
	local folder=Instance.new("Folder",workspace)
	folder.Name="Berkeley Landscape"
	for _,prop in data.props do
		local kind,pt=prop[1],prop[2]
		local model=Instance.new("Model",folder)
		model.Name=kind
		local base=CF(unpack(pt))
		if kind=="tree" then
			tree(model,base,Random.new(math.floor(pt[1]*71+pt[3]*11)))
		elseif kind=="lamp" then
			part(model,"Post",V(.55,13,.55),base*CF(0,6.2,0),C(64,73,66),Enum.Material.Metal)
			part(model,"Globe",V(2.2,2.7,2.2),base*CF(0,13,0),C(240,226,187),Enum.Material.Glass,Enum.PartType.Ball)
			part(model,"Cap",V(2,.35,2),base*CF(0,14.4,0),C(69,77,68),Enum.Material.Metal)
		else
			for _,dx in {-2.2,2.2} do
				part(model,"Support",V(.55,1.8,1.5),base*CF(dx,.65,0),C(74,75,64),Enum.Material.Metal)
			end
			part(model,"Seat",V(6.5,.5,1.9),base*CF(0,1.55,0),C(148,100,58),Enum.Material.WoodPlanks)
			part(model,"Back",V(6.5,1.6,.34),base*CF(0,2.6,.85),C(148,100,58),Enum.Material.WoodPlanks)
		end
	end
	local spawn=Instance.new("SpawnLocation")
	spawn.Name="Plaza Spawn"
	spawn.Anchored,spawn.Transparency,spawn.Neutral=true,1,true
	spawn.Size=V(7,.5,7)
	local point=V(unpack(data.spawn))
	local params=RaycastParams.new()
	params.FilterType=Enum.RaycastFilterType.Include
	params.FilterDescendantsInstances={terrain}
	local ground=workspace:Raycast(point+V(0,100,0),V(0,-200,0),params)
	spawn.CFrame=CF((ground and ground.Position or point)+V(0,.65,0))
	spawn.Duration=0
	spawn.Parent=folder
end
return Landscape
