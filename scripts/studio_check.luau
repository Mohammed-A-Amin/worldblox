-- Select the imported campus Model in Studio, then paste this into the Command Bar.
local selected = game:GetService("Selection"):Get()
assert(#selected == 1 and selected[1]:IsA("Model"), "Select the imported campus model")
local campus = selected[1]
local _, size = campus:GetBoundingBox()
local count = 0
for _, child in campus:GetDescendants() do
    if child:IsA("MeshPart") then
        count += 1
    end
end
print(("Campus measures %.1f × %.1f studs horizontally; %d MeshParts"):format(size.X, size.Z, count))
print("The Berkeley reference is 5593.3 × 2893.8 studs with upright axes.")
