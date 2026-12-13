"""Draw a matched center section and test visibility from the west approach."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
profile = json.loads((HERE / "native-profile.json").read_text())
depths = np.array(profile["depths_m"])
native = np.array(profile["highest_walkable_navd88_m"][1])
points = np.load(HERE / "packed-portal.npz")["points"]
head = points[np.all((points[:,:,0]>=-2.401)&(points[:,:,0]<=.881),axis=1)]
assert len(head)>=12
face = head[np.all(np.isclose(head[:,:,2],8.75,atol=1e-5),axis=1)]
assert len(face)==2
face_min,face_max = face[:,:,1].min(),face[:,:,1].max()
eye_depth, eye_height = 11.75, float(np.interp(11.75,depths,native)) + 1.65
probe_depth = depths[(depths>=8.75)&(depths<=eye_depth)]
floor = np.interp(probe_depth,depths,native)
ray_results = []
for height in np.linspace(face_min+.03,face_max-.03,13):
    ray = np.interp(probe_depth,[8.75,eye_depth],[height,eye_height])
    ray_results.append(float(np.min(ray-floor)))
assert min(ray_results)>.25
img=Image.new("RGB",(1060,385),"#f6f4ef")
draw=ImageDraw.Draw(img)
for panel, title in enumerate(("V21 baseline", "V21 candidate")):
    x0=35+panel*530
    def point(depth,height):
        return x0+(12-depth)*89, 323-(height-101.9)*63
    draw.text((x0,19),title,fill="#191e21",font_size=22)
    for height in range(102,107):
        x,y=point(12,height)
        draw.line((x,y,x+445,y),fill="#d9d6ce")
        draw.text((x+451,y-6),str(height),fill="#555452")
    draw.polygon([point(12,101.9),*(point(d,h) for d,h in reversed(list(zip(depths,native)))),point(7,101.9)],
                 fill="#c9ccd0")
    draw.line([point(d,h) for d,h in zip(depths,native)],fill="#4a5965",width=3)
    draw.ellipse((point(eye_depth,eye_height)[0]-4,point(eye_depth,eye_height)[1]-4,
                  point(eye_depth,eye_height)[0]+4,point(eye_depth,eye_height)[1]+4),fill="#15555e")
    if panel:
        draw.rectangle([point(8.75,face_max),point(8.05,face_min)],fill="#e3d5aa",outline="#5f4b25",width=2)
        draw.line([point(eye_depth,eye_height),point(8.75,(face_min+face_max)/2)],fill="#15555e",width=2)
        draw.text((x0+302,67),"Added masonry head",fill="#514025",font_size=14)
    draw.text((x0,343),"West approach",fill="#555452",font_size=15)
    draw.text((x0+324,343),"Toward building",fill="#555452",font_size=15)
img.save(HERE / "west-portal-section.png")
receipt_path = HERE / "receipt.json"
receipt = json.loads(receipt_path.read_text())
receipt['native_checks']['section_visibility'] = {
    'eye_station_m':-.75,'eye_outward_m':eye_depth,'eye_height_above_native_floor_m':1.65,
    'lintel_face_height_navd88_m':[float(face_min),float(face_max)],
    'unobstructed_samples_against_local_packed_walkable_triangles':len(ray_results),
    'min_clearance_above_native_floor_m':min(ray_results),
    'scope':'Single center section and sampled local terrain only. Full scene occluders and Studio rendering were not tested.',
    'figure':'west-portal-section.png',
}
receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
