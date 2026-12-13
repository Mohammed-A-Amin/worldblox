from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from PIL import Image,ImageDraw,ImageFont,ImageEnhance
import numpy as np
from pyproj import Transformer
from shapely.geometry import shape
import shapely
R=Path(__file__).resolve().parent
land=shape(json.loads(Path('.cache/san-francisco/land.geojson').read_bytes())['geometry'])
tr=Transformer.from_crs(4326,3857,always_xy=True)
polys=list(shapely.transform(land,tr.transform,interleaved=False).geoms)
def font(n,b=False):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial '+('Bold' if b else '')+'.ttf' if b else '/System/Library/Fonts/Supplemental/Arial.ttf',n)
ink='#162e38'; accent=(255,207,75)
def mapview(label,center,w,h,pix):
    cx,cy=tr.transform(*center); left,top=cx-w*pix/2,cy+h*pix/2
    bbox=[left,top-h*pix,left+w*pix,top]
    params=dict(bbox=','.join(str(i) for i in bbox),bboxSR=3857,imageSR=3857,size=f'{w},{h}',format='jpg',f='image')
    uri='https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/export?'+urlencode(params)
    path=R/(label+'.jpg')
    if not path.is_file():
        im=Image.open(BytesIO(urlopen(uri,timeout=40).read())).convert('RGB')
        im.save(path,quality=95)
    im=Image.open(path).convert('RGB')
    assert im.size==(w,h)
    im=ImageEnhance.Color(im).enhance(.82)
    if label=='offshore':
        a=np.array(im); a[(a.min(axis=2)>243)]=[44,62,82]; im=Image.fromarray(a)
    if label=='regional': im=Image.new('RGB',(w,h),'#2c4554')
    d=ImageDraw.Draw(im)
    def px(x,y):return ((x-left)/pix,(top-y)/pix)
    for p in polys:
        if p.bounds[2]<left or p.bounds[0]>bbox[2] or p.bounds[3]<bbox[1] or p.bounds[1]>top:continue
        pts=[px(x,y) for x,y in p.exterior.coords]
        if label=='regional': d.polygon(pts,fill='#9eaf9e')
        d.line(pts,fill='#304046',width=5); d.line(pts,fill=accent,width=3)
        for ring in p.interiors:d.line([px(x,y) for x,y in ring.coords],fill=accent,width=1)
    return im,lambda lon,lat:px(*tr.transform(lon,lat))
def annotate(im,p,items):
    d=ImageDraw.Draw(im); f=font(17,True)
    for name,geo,offset in items:
        x,y=p(*geo); x2,y2=x+offset[0],y+offset[1]
        d.line([(x,y),(x2,y2)],fill='#fff9e8',width=2); d.ellipse([x-3,y-3,x+3,y+3],fill=accent,outline='#15262e',width=1)
        tw=d.textlength(name,font=f); tx=x2 if offset[0]>=0 else x2-tw
        tx=max(6,min(tx,im.width-tw-6)); ty=max(3,min(y2-11,im.height-22))
        d.rounded_rectangle((tx-4,ty-1,tx+tw+4,ty+20),3,fill='#1c323b'); d.text((tx,ty),name,font=f,fill='white')
with ThreadPoolExecutor(3) as pool:
    out=list(pool.map(lambda args:mapview(*args),[('main',(-122.426,37.7835),1152,1120,21.2),('offshore',(-123.045,37.7365),440,335,42.),('regional',(-122.724,37.765),440,235,223.)]))
(main,p),(off,q),(reg,r)=out
annotate(main,p,[('Golden Gate Bridge',(-122.4784,37.818),(-27,-20)),('Presidio',(-122.469,37.7995),(-25,-12)),('Golden Gate Park',(-122.4793,37.7692),(-22,-17)),('Sunset',(-122.492,37.7508),(-18,16)),('Mission',(-122.418,37.758),(-20,17)),('North Beach',(-122.4103,37.8005),(-10,-30)),('Downtown',(-122.4026,37.7897),(19,15)),('Alcatraz',(-122.4229,37.8269),(-20,-14)),('Treasure Island',(-122.3706,37.823),(13,-16)),('Bayview',(-122.3887,37.732),(20,16)),('Angel Island (SF portion)',(-122.419,37.862),(-30,11))])
annotate(off,q,[('North Farallon',(-123.104,37.771),(-12,-16)),('Southeast Farallon',(-123.002,37.698),(12,19))])
annotate(reg,r,[('SF',(-122.431,37.765),(8,-19)),('Farallons',(-123.004,37.698),(5,18))])
canvas=Image.new('RGB',(1664,1304),'#f7f6f1');d=ImageDraw.Draw(canvas)
d.text((28,16),'San Francisco',font=font(51,True),fill=ink);d.text((30,80),'Aerial view of the Worldblox reconstruction area',font=font(26),fill=ink)
canvas.paste(main,(28,132)); canvas.paste(off,(1200,196));canvas.paste(reg,(1200,677))
d.text((1200,137),'Farallon Islands',font=font(30,True),fill=ink);d.text((1200,544),'Offshore detail · water gaps in blue',font=font(20),fill=ink)
d.text((1200,613),'Where the islands sit',font=font(28,True),fill=ink);d.text((1200,929),'Locator map · north is up',font=font(19),fill=ink)
d.line((1200,1021,1256,1021),fill='#b58911',width=5);d.text((1268,1006),'Included land boundary',font=font(23,True),fill=ink)
d.multiline_text((1200,1069),'120.8 km² of land\n20 separate land areas',font=font(24),fill=ink,spacing=9)
d.text((30,1269),'USGS / USDA aerial imagery   •   2026 U.S. Census TIGER/Line, San Francisco County land faces',font=font(18),fill=ink)
canvas.save(R/'san-francisco-aerial-footprint.jpg',quality=91);canvas.thumbnail((850,700));canvas.save(R/'preview.jpg')
