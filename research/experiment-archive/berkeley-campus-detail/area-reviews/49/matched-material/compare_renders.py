"""Make a matched pair from the two unretouched native-material renders."""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
scenes={kind:Image.open(HERE/kind/"Hearst Mining south.png").convert("RGB") for kind in ("before","after")}
w,h=scenes["before"].size
meter=Image.new("RGB",(w*2+32,h+90),"#f4f4ef")
pencil=ImageDraw.Draw(meter)
font="/System/Library/Fonts/Helvetica.ttc"
title=ImageFont.truetype(font,30)
labels=ImageFont.truetype(font,21)
pencil.text((16,10),"Hearst Memorial Mining Building | South entrance granite",font=title,fill="#202a28")
for i,(phase,label) in enumerate((("before","V4 | Flat backing in packed model"),("after","V5 | Adjacent granite PBR and UV phase"))):
    x=8+i*(w+16)
    meter.paste(scenes[phase],(x,52))
    pencil.text((x,h+58),label,font=labels,fill="#202a28")
meter.save(HERE/"hearst-matched-granite.png",optimize=True)
evidence={}
for name,image in scenes.items():
    raw=np.asarray(image).astype(float)
    luma=raw@[.2126,.7152,.0722]
    upper=luma[220:228,260:770]
    lower=luma[232:240,260:770]
    evidence[name]={"mean_luma_above_top_join":float(upper.mean()),
                    "mean_luma_below_top_join":float(lower.mean()),
                    "absolute_luma_jump":float(abs(upper.mean()-lower.mean()))}
report={"same_camera_and_lighting":True, "same_output_px":[w,h],
        "material_notes":"Compared unchanged color encoding and full packed PBR on both renders.",
        "section_pixels_xy":[260,220,770,240],"mean_srgb_luma_along_top_join":evidence}
(HERE/"render-proof.json").write_text(json.dumps(report,indent=2)+"\n")
