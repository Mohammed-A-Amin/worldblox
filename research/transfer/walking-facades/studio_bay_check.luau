    for name, probe in meta.probeParts do
        local part = assert(model:FindFirstChild(name))
        local reopened = assert(asset:CreateEditableMeshAsync(part.MeshContent))
        local positions = {}
        for _, id in reopened:GetVertices() do
            table.insert(positions, part.CFrame * (reopened:GetPosition(id) * (part.Size / part.MeshSize)))
        end
        local worst = 0
        for _, sample in probe.samples do
            local distance = math.huge
            for _, pos in positions do
                distance = math.min(distance, (pos-vector3(sample)).Magnitude)
            end
            worst = math.max(worst,distance)
        end
        local faces = #reopened:GetFaces()
        print("WBLX_BAY_PROBE",http:JSONEncode({part=name,faces=faces,vertices=#positions,
            samples=#probe.samples,maxErrorMeters=worst*.28,colorCount=#reopened:GetColors()}))
        reopened:Destroy()
        assert(faces==probe.faces and worst*.28<.01,"Native facade readback failed")
    end
