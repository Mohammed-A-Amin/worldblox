local data = require(script.Parent.Map)
local Buildings = {}
local V, CF = Vector3.new, CFrame.new
local C = Color3.fromRGB
local stone, brick = Enum.Material.Limestone, Enum.Material.Brick
local profiles = {
	Classical = {wall=C(214,193,154), trim=C(240,224,190), mat=stone, bay=11, floor=13, pilasters=true},
	Workshop = {wall=C(188,147,105), trim=C(226,202,164), mat=brick, bay=12, floor=12, pilasters=false},
	Gallery = {wall=C(220,194,149), trim=C(172,128,88), mat=Enum.Material.Sandstone, bay=13, floor=13, pilasters=true},
	StudentCenter = {wall=C(182,155,118), trim=C(225,211,181), mat=Enum.Material.Concrete, bay=14, floor=12, pilasters=false},
}
local function part(parent, name, size, cf, color, mat, class)
	local p = Instance.new(class or "Part")
	p.Name, p.Anchored, p.Size, p.CFrame, p.Color, p.Material = name,true,size,cf,color,mat
	p.TopSurface, p.BottomSurface = Enum.SurfaceType.Smooth, Enum.SurfaceType.Smooth
	p.Parent = parent
	return p
end
local function frames(parent, style, p)
	local folder = Instance.new("Folder")
	folder.Name, folder.Parent = style,parent
	local function newModule(name)
		local model=Instance.new("Model")
		model.Name, model.Parent=name,folder
		return model
	end
	local window = newModule("SashWindow")
	local glass=part(window,"Dark glazing",V(5.0,6.4,0.35),CF(),C(54,78,85),Enum.Material.Glass)
	window.PrimaryPart=glass
	part(window,"Head",V(6.0,0.55,0.9),CF(0,3.36,0),p.trim,stone)
	part(window,"Sill",V(6.1,0.55,1.0),CF(0,-3.36,0),p.trim,stone)
	for _,dx in {-2.55,2.55} do
		part(window,"Jamb",V(.36,6.4,.58),CF(dx,0,0),p.trim,stone)
	end
	part(window,"Mullion",V(.15,6.3,.18),CF(0,0,-.22),p.trim,Enum.Material.Metal)
	part(window,"Transom",V(5.0,.19,.18),CF(0,1,-.22),p.trim,Enum.Material.Metal)
	local door=newModule("Entry")
	door.PrimaryPart=part(door,"Double door",V(6.6,8,.5),CF(),C(81,64,48),Enum.Material.Wood)
	for _,dx in {-1.55,1.55} do
		part(door,"Glazed panel",V(2.65,3,.3),CF(dx,1.25,-.28),glass.Color,Enum.Material.Glass)
	end
	part(door,"Stone lintel",V(8.6,1,1.8),CF(0,4.4,0),p.trim,stone)
	return folder
end
local function cloneAt(template,parent,cf)
	local clone=template:Clone()
	clone:PivotTo(cf)
	clone.Parent=parent
end
local function roofTriangle(model,a,b,c)
	local ab,ac,bc=b-a,c-a,c-b
	if ab.Magnitude>ac.Magnitude and ab.Magnitude>bc.Magnitude then a,c=c,a
	elseif ac.Magnitude>bc.Magnitude then a,b=b,a end
	ab,ac,bc=b-a,c-a,c-b
	local cross=ac:Cross(ab)
	if cross.Magnitude<0.02 then return end
	local right,back=cross.Unit,bc.Unit
	local up=back:Cross(right).Unit
	local h=math.abs(ab:Dot(up))
	for _,s in {{(a+b)/2,right,back,math.abs(ab:Dot(back))},{(a+c)/2,-right,-back,math.abs(ac:Dot(back))}} do
		if s[4]>.05 then
			part(model,"Roof deck",V(.65,h,s[4]),CFrame.fromMatrix(s[1],s[2],up,s[3]),C(95,91,84),Enum.Material.Concrete,"WedgePart")
		end
	end
end
local function wall(model,w,top,p,kit,rng,entry,wallColor,bayWidth)
	local a,b=V(unpack(w[1])),V(unpack(w[2]))
	local edge=V(b.X-a.X,0,b.Z-a.Z)
	if edge.Magnitude<.12 then return end
	local length=edge.Magnitude
	local face=V(edge.Z,0,-edge.X).Unit
	local center=V((a.X+b.X)/2,0,(a.Z+b.Z)/2)
	local cf=CFrame.lookAt(center,center+face)
	local base=math.min(a.Y,b.Y)-4
	local floorBase=math.max(a.Y,b.Y)
	part(model,"Wall",V(length,top-base,1),cf*CF(0,(base+top)/2,0),wallColor,p.mat)
	if w[3] then return end
	part(model,"Cornice",V(length+.35,1.0,2.1),cf*CF(0,top-.6,0),p.trim,stone)
	part(model,"Stringcourse",V(length,.48,1.45),cf*CF(0,top-2.0,0),p.trim,stone)
	local bays=math.floor(length/bayWidth)
	if bays<1 then return end
	local floors=math.max(1,math.floor((top-floorBase-1)/p.floor+.12))
	local pitch=(top-floorBase-2)/floors
	for bay=1,bays do
		local x=(bay-.5)*length/bays-length/2
		for level=1,floors do
			local door=entry and level==1 and bay==math.ceil(bays/2)
			local localGround=a.Y+(b.Y-a.Y)*((bay-.5)/bays)
			local y=door and localGround+4 or floorBase+(level-.5)*pitch
			if door or (pitch>7.5 and (p.pilasters or rng:NextNumber()>.07)) then
				cloneAt(door and kit.Entry or kit.SashWindow,model,cf*CF(x,y,-.64))
			end
		end
		if p.pilasters and bay%2==0 and bay<bays then
			part(model,"Pilaster",V(.9,top-base-1,1.55),cf*CF(x+length/bays/2,(top+base-1)/2,0),p.trim,stone)
		end
	end
end
function Buildings.build()
	local old=workspace:FindFirstChild("Berkeley Buildings")
	if old then old:Destroy() end
	local folder=Instance.new("Folder",workspace)
	folder.Name="Berkeley Buildings"
	local library=script.Parent:FindFirstChild("Facade Kits") or Instance.new("Folder",script.Parent)
	library.Name="Facade Kits"
	for _,b in data.buildings do
		local p=profiles[b.style]
		local kit=library:FindFirstChild(b.style) or frames(library,b.style,p)
		local seed=tonumber(string.match(b.id,"%d+"))
		local rng=Random.new(seed)
		local color=p.wall:Lerp(C(147,123,102),rng:NextNumber(0,.19))
		local bayWidth=p.bay*rng:NextNumber(.92,1.08)
		local model=Instance.new("Model",folder)
		model.Name=b.name
		model:SetAttribute("MapID",b.id)
		model:SetAttribute("FacadeKit",b.style)
		model:SetAttribute("Seed",seed)
		local longest,entry=0,nil
		for i,w in b.walls do
			local length=(V(unpack(w[1]))-V(unpack(w[2]))).Magnitude
			if not w[3] and length>longest then longest,entry=length,i end
		end
		for i,w in b.walls do wall(model,w,b.top,p,kit,rng,i==entry,color,bayWidth) end
		for _,tri in b.roof do
			local v={}
			for i,pt in tri do v[i]=V(pt[1],b.top,pt[3]) end
			roofTriangle(model,v[1],v[2],v[3])
		end
	end
end
return Buildings
