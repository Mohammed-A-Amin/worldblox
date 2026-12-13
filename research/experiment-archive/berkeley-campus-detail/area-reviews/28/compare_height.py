"""Render matching top-down geometry height panels from the exported replacement."""
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from probe import IDS, OUT, read
from worldblox.experiment import mesh_heights

patch = read(OUT / "roof-patch.json")
origin = patch["assembled_origin_east_up_south_m"]
scene = trimesh.load(OUT / patch["glb"], force="scene", process=False)
for ident in IDS:
    data = np.load(OUT / f"{ident}-diagnostic.npz")
    gx, gz = np.meshgrid(data["x"], data["z"])
    roof = scene.geometry[ident].copy().apply_translation(origin)
    after = mesh_heights(roof, np.c_[gx.ravel(), gz.ravel()]).reshape(gx.shape)
    width, height = gx.shape[1]*3, gx.shape[0]*3
    canvas = Image.new("RGB", (width*3, height+22), "#161d26")
    draw = ImageDraw.Draw(canvas)
    for column, (name, levels) in enumerate([
        ("Packed complete build", data["built"]), ("Reloaded replacement", after),
        ("Independent 2018–19 LiDAR", data["older"]),
    ]):
        lit = np.isfinite(data["built"]) & np.isfinite(levels)
        val = np.nan_to_num(np.clip((levels-99)/18, 0, 1))
        rgb = 255 * np.stack([val, 1-2*abs(val-0.5), 1-val], axis=-1)
        rgb[~lit] = (22, 29, 38)
        panel = Image.fromarray(rgb.astype("uint8")).resize((width, height), Image.Resampling.NEAREST)
        canvas.paste(panel, (column*width, 22))
        draw.text((column*width+7, 4), name, fill="white")
    canvas.save(OUT / f"{ident}-height-comparison.jpg", quality=92)
