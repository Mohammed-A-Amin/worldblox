local scene={}
function scene.camera()
	local camera=workspace.CurrentCamera
	if camera then
		local target=Vector3.new(348,43,425)
		camera.CFrame=CFrame.lookAt(Vector3.new(278,49,325),target)
		camera.Focus=CFrame.new(target)
	end
end
function scene.build()
	require(script.Parent.Landscape).build()
	require(script.Parent.Buildings).build()
	local lighting=game:GetService("Lighting")
	lighting.ClockTime=14.4
	lighting.Brightness=2.3
	lighting.Ambient=Color3.fromRGB(108,113,117)
	lighting.OutdoorAmbient=Color3.fromRGB(145,147,143)
	lighting.GlobalShadows=true
	workspace:SetAttribute("WorldbloxBaked",true)
	scene.camera()
end
return scene
