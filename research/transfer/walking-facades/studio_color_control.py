"""Render equivalent flat texture, linear-byte and sRGB-byte swatches in one Studio view."""
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image

from scripts.preview_south_hall import pack_glb
from worldblox.export import linear_colors

if __name__=="__main__":
    out=Path("build/studio-color-control")
    out.mkdir(exist_ok=True)
    sc=trimesh.Scene()
    for i,rgb in enumerate(((190,181,159),(83,99,105),(108,143,83),(90,90,90))):
        for j,mode in enumerate(("linear","srgb","texture")):
            mesh=trimesh.creation.box([1.8,.82,.08])
            mesh.apply_translation([(j-1)*2.05,(1.5-i)*1.08,0])
            if mode=="texture":
                mat=trimesh.visual.material.PBRMaterial(name="color"+str(i),baseColorTexture=Image.new("RGB",(4,4),rgb),
                                                       metallicFactor=0,roughnessFactor=1)
                mesh.visual=trimesh.visual.TextureVisuals(uv=np.full((len(mesh.vertices),2),.5),material=mat)
            else:
                mesh.visual.vertex_colors=linear_colors([[*rgb,255]])[0] if mode=="linear" else [*rgb,255]
            sc.add_geometry(mesh,node_name=f"row{i}_{mode}")
    glb=out/"control.glb";glb.write_bytes(sc.export(file_type="glb"))
    pack_glb(glb,out/"Color Control.rbxlx",preview=dict(title="Worldblox | Color controls",
             camera=dict(eye=[0,0,22],target=[0,0,0])))
    script=Path("scripts/preview_south_hall.luau").read_text()
    # The fixture deliberately feeds both encodings to AddColor as stored.
    # Isolate the variable even when the normal production path converts RGB.
    marker = "local function buildMesh(info, bytes)"
    script = script.replace(marker, "for byte=0,255 do displayChannel[byte]=byte/255 end\n"+marker)
    (out/"preview.luau").write_text(script)
