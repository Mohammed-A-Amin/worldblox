"""Make a local geographic file index for the detailed San Francisco native release."""
import html
import json
from math import asinh, pi, radians, tan
from pathlib import Path
import shutil
from urllib.parse import quote

root = Path('build/san-francisco-detailed')
source = Path('build/sf-city-work/aerial')
index = json.loads((root/'index.json').read_bytes())
rows = index['districts']
assert index['selection_count'] == len(rows) and not index['failure_count']
assets = root/'atlas-images'
assets.mkdir(exist_ok=True)

def mercator(lon, lat):
    return (6378137 * radians(lon), 6378137 * asinh(tan(radians(lat))))

def href(row):
    return 'Roblox%20Studio/' + quote(row['id']) + '.rbxlx'

def choose(lon, lat):
    return next(row for row in rows if row['bounds_wsen'][0] <= lon < row['bounds_wsen'][2]
                and row['bounds_wsen'][1] < lat <= row['bounds_wsen'][3])

def tilemap(label, title, center, width, height, meters_per_pixel, offshore):
    shutil.copyfile(source/(label+'.jpg'), assets/(label+'.jpg'))
    cx, cy = mercator(*center)
    def pct(lon, lat):
        x, y = mercator(lon,lat)
        return 50 + 100*(x-cx)/(width*meters_per_pixel), 50 - 100*(y-cy)/(height*meters_per_pixel)
    links = []
    for row in rows:
        west,south,east,north = row['bounds_wsen']
        if (west < -122.90) != offshore:
            continue
        left,top = pct(west,north)
        right,bottom = pct(east,south)
        caption = html.escape(f"{row['id']} · {row['facade_modules']:,} facade placements")
        links.append(f'<a class="tile" href="{href(row)}" style="left:{left:.7f}%;top:{top:.7f}%;width:{right-left:.7f}%;height:{bottom-top:.7f}%" aria-label="{caption}" title="{caption}"></a>')
    return f'<section><h2>{title}</h2><div class="map" style="aspect-ratio:{width}/{height}"><img src="atlas-images/{label}.jpg" alt="USGS aerial imagery of {title}">{"".join(links)}</div></section>'

main = tilemap('main','Mainland and bay islands',(-122.426,37.7835),1152,1120,21.2,False)
offshore = tilemap('offshore','Farallon Islands',(-123.045,37.7365),440,335,42.0,True)
named = {'North Beach · Washington Square':(-122.4103,37.8006),'Financial District':(-122.40135,37.7921),
         'Alamo Square':(-122.43305,37.7762),'Mission · 24th Street':(-122.41825,37.7526),
         'Outer Sunset':(-122.49685,37.75265),'Dogpatch':(-122.387,37.7582),
         'Golden Gate Park':(-122.4793,37.7692),'Alcatraz':(-122.4229,37.8269)}
shortcuts = ['<li><a href="Northeast%20San%20Francisco/Financial%20District%20and%20Embarcadero.rbxlx">FiDi to the Ferry Building</a><small>Combined place</small></li>']
for name, coords in named.items():
    row = choose(*coords)
    shortcuts.append(f'<li><a href="{href(row)}">{html.escape(name)}</a><small>{row["id"]}</small></li>')

page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>San Francisco districts · Worldblox</title><style>
*{{box-sizing:border-box}}body{{font-family:Inter,-apple-system,BlinkMacSystemFont,Arial,sans-serif;margin:0;background:#f4f4ed;color:#152e34}}
main,footer{{max-width:1350px;margin:auto;padding:28px clamp(16px,4vw,68px)}}h1{{font-size:clamp(40px,6vw,80px);letter-spacing:-.055em;line-height:1;margin:10px 0}}h2{{font-size:19px;letter-spacing:-.02em;margin:8px 0 12px}}
p{{line-height:1.5;margin:12px 0}}.layout{{display:grid;grid-template-columns:minmax(0,1.9fr) minmax(260px,1fr);gap:26px}}.map{{position:relative;overflow:hidden;background:#d5dcd7;border:1px solid #6e807f}}.map img{{width:100%;height:100%;display:block}}
.tile{{display:block;position:absolute;border:.6px solid #ffdc7d8f;background:#ffd27d0d}}.tile:focus-visible,.tile:hover{{background:#ffd27e9c;outline:2px solid #fff;z-index:1}}a{{color:#20535b;text-underline-offset:3px}}
ul{{list-style:none;margin:0;padding:0}}li{{border-top:1px solid #bdc9bd;display:flex;justify-content:space-between;align-items:baseline;padding:7px 0}}small{{color:#52625f}}aside section+section{{margin-top:22px}}footer{{font-size:13px}}@media(max-width:800px){{.layout{{grid-template-columns:1fr}}}}</style>
<main><h1>San Francisco</h1><p>Select a square for its local Roblox Studio file. The {len(rows)} districts are 640 m across and use 0.28 m per stud.</p>
<div class="layout">{main}<aside><section><h2>Open a location</h2><ul>{''.join(shortcuts)}</ul></section>{offshore}</aside></div></main>
<footer>Imagery from the <a href="https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer">USGS National Map</a>.
District selection uses Census TIGER/Line land faces and mapped infrastructure from OpenStreetMap. <a href="districts.geojson">District bounds and file names</a>.</footer></html>"""
(root/'San Francisco districts.html').write_text(page)
geo = []
for row in rows:
    west,south,east,north = row['bounds_wsen']
    ring = [[west,south],[east,south],[east,north],[west,north],[west,south]]
    geo.append({'type':'Feature','id':row['id'],'geometry':{'type':'Polygon','coordinates':[ring]},
                'properties':{'district':row['id'],'studio_place':'Roblox Studio/'+row['id']+'.rbxlx',
                              'meters_per_stud':row['meters_per_stud'],'facade_placements':row['facade_modules'],
                              'recessed_openings':row['openings']}})
(root/'districts.geojson').write_text(json.dumps({'type':'FeatureCollection','features':geo},separators=(',',':'))+'\n')
print(f'Wrote {len(rows)} district links, {len(named)} named places and matching GeoJSON bounds.')
