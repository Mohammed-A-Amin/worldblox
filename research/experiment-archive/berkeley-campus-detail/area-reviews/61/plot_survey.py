"""Render survey elevation and OSM edge traces around the east elevation."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
points = np.load(HERE / "survey-2021.npy")
edges = json.loads(Path("build/wall-observability/edges.json").read_text())["features"]
extent = (245, 193, 281, 270)
scale = 10
image = Image.new("RGB", (360, 770), "white")
draw = ImageDraw.Draw(image)

def pixel(east, south):
    return ((east - extent[0]) * scale, (south - extent[1]) * scale)

for east, south, elev in points[points[:, 2].argsort(), :3]:
    if elev < 83:
        dot = int(np.clip((elev - 75) * 31, 0, 248))
        draw.point(pixel(east, south), fill=(dot, 40, 255 - dot))
for idx in range(245, 281, 5):
    draw.line([pixel(idx, 193), pixel(idx, 270)], fill="#999999")
    draw.text(pixel(idx, 194), str(idx), fill="black")
for idx in range(195, 270, 5):
    draw.text(pixel(278, idx), str(idx), fill="black")
for key, edge in edges.items():
    if edge["feature"] == "w24024680":
        pos = np.array(edge["start"])
        end = pos + edge["length_m"] * np.array(edge["axis"])
        draw.line([pixel(*pos), pixel(*end)], fill="#22aa33", width=2)
        draw.text(pixel(*((pos + end) / 2)), key[-2:], fill="black")
image.save(HERE / "survey-plan.png")
