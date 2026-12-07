require(game:GetService("ReplicatedStorage").WorldbloxPreview.Build).build()
local model = workspace:WaitForChild("Worldblox Preview")
local camera = workspace.CurrentCamera
local eye, target = model:GetAttribute("Eye"), model:GetAttribute("Target")
camera.CameraType = Enum.CameraType.Scriptable
camera.FieldOfView = 55
camera.CFrame = CFrame.lookAt(eye, target)
camera.Focus = CFrame.new(target)
