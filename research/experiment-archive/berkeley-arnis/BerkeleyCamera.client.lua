local ContextActionService = game:GetService("ContextActionService")
local camera = workspace.CurrentCamera
local function overview()
    camera.CameraType = Enum.CameraType.Scriptable
    camera.CFrame = CFrame.lookAt(Vector3.new(-810, 4500, 5900), Vector3.new(0, 30, 0))
end

overview()
ContextActionService:BindAction("BerkeleyOverview", function(_, state)
    if state == Enum.UserInputState.Begin then
        overview()
    end
end, false, Enum.KeyCode.One)
ContextActionService:BindAction("BerkeleyFreeCamera", function(_, state)
    if state == Enum.UserInputState.Begin then
        camera.CameraType = Enum.CameraType.Custom
    end
end, false, Enum.KeyCode.Two)
