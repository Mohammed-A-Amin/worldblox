"""Create local Studio import helpers from the same placement manifest as the GLBs."""

import argparse
import base64
import xml.etree.ElementTree as ET
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def folder(parent, cls, name):
    item = ET.SubElement(parent, "Item", {"class": cls})
    props = ET.SubElement(item, "Properties")
    ET.SubElement(props, "string", name="Name").text = name
    return item


def put(parent, name, value):
    item = folder(parent, "StringValue", name)
    ET.SubElement(item.find("Properties"), "string", name="Value").text = value


def put_bytes(parent, key, payload):
    """Keep individual StringValues below the 200,000-byte Studio limit."""
    group = folder(parent, "Folder", key)
    text = base64.b64encode(payload).decode()
    for start in range(0, len(text), 65536):
        put(group, f"{start // 65536:05}", text[start : start + 65536])


def texture_sources(material):
    base = material.baseColorTexture
    image = base.convert("RGBA") if base else Image.new("RGBA", (1, 1), "white")
    if material.baseColorFactor is not None:
        factors = np.asarray(material.baseColorFactor, dtype=float) / 255
        encoded = np.asarray(image, dtype=float) / 255
        srgb = encoded[:, :, :3]
        linear = (
            np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
            * factors[:3]
        )
        encoded[:, :, :3] = np.where(
            linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
        )
        encoded[:, :, 3] *= factors[3]
        image = Image.fromarray(np.rint(encoded * 255).clip(0, 255).astype("uint8"))
    yield "ColorMap", image
    if material.normalTexture is not None:
        yield "NormalMap", material.normalTexture.convert("RGBA")
    orm = material.metallicRoughnessTexture
    for name, band, factor in (
        ("RoughnessMap", 1, material.roughnessFactor),
        ("MetalnessMap", 2, material.metallicFactor),
    ):
        value = 1.0 if factor is None else float(factor)
        component = (
            np.asarray(orm.convert("RGB"))[:, :, band]
            if orm is not None
            else np.full((1, 1), 255)
        )
        yield (
            name,
            Image.fromarray(
                np.rint(component * value).clip(0, 255).astype("uint8")
            ).convert("RGBA"),
        )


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
