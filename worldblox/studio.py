"""Create local Studio import helpers from the same placement manifest as the GLBs."""

import argparse
import json
from pathlib import Path

import trimesh


def write_helpers(output, manifest):
    # Import tile files as individual Models with Set Pivot to Scene Origin enabled.
    # Absolute placement makes the command repeatable, even after moving a tile.
    placements = []
    scale = manifest["meters_per_stud"]
    for tile in manifest["tiles"]:
        coords = ", ".join(
            f"{v / scale:.8f}" for v in tile["translation_in_assembled_m"]
        )
        placements.append(f'    ["{tile["id"]}"] = CFrame.new({coords}),')
    source = (
        """-- Select imported tile Models named as their filenames. Use Meter and Set Pivot to Scene Origin.
local poses = {
"""
        + "\n".join(placements)
        + """
}
local moved = 0
for _, tile in game:GetService("Selection"):Get() do
    local pose = poses[tile.Name]
    if pose and tile:IsA("Model") then
        tile:PivotTo(pose)
        moved += 1
    end
end
print(("Placed %d selected Worldblox tiles"):format(moved))
"""
    )
    (output / "place_tiles.luau").write_text(source)
    bar = trimesh.creation.box(extents=[28, 0.28, 0.28])
    (output / "scale-28m.glb").write_bytes(bar.export(file_type="glb"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    write_helpers(path, json.loads((path / "manifest.json").read_text()))
