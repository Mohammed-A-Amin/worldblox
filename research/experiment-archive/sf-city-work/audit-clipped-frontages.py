from verify_district_terrain import child, item_name
from worldblox.mapdata import load_map
from worldblox.grid import Grid
from shapely.geometry import Point
from pathlib import Path
from collections import Counter
import subprocess,xml.etree.ElementTree as ET,json,numpy as np
city=Path('build/san-francisco-detailed');pairs=[];frame=Grid(json.loads((city/'selection.json').read_bytes())['frame_bounds_wsen'])
for fid,side in [('x15_z6','east'),('x16_z6','west')]:
 p=city/'districts'/fid;d=json.loads((p/'district.json').read_bytes());g=Grid(d['bounds_wsen']);clipped=json.loads((p/'place.rbxlx.zst.sources.json').read_bytes())['features'];full={i:s for i,s,_ in load_map(g,Path('.cache/san-francisco/detailed-cache/osm'))[0] if clipped.get(i)}
 with subprocess.Popen(['zstd','-dcq',p/'place.rbxlx.zst'],stdout=subprocess.PIPE) as proc:doc=ET.parse(proc.stdout).getroot();assert proc.wait()==0
 pv=child(child(doc,'ReplicatedStorage'),'WorldbloxPreview');bs=child(pv,'FacadeBatches');items=[item for batch in bs.iterfind('Item') for item in json.loads(batch.findtext("Properties/string[@name='Value']"))]
 # Convert local facade positions from meters in the centered place back into district projection.
 origin=frame.lonlat(*np.array(d['shared_origin_studs'])[[0,2]]*d['meters_per_stud']);ox,oz=g.project(*origin)
 results=[];edge_x=g.width if side=='east' else 0
 for item in items:
  if item['feature'] not in full or abs(item['along'][0])>.001:continue
  x=ox+item['xyz'][0];z=oz+item['xyz'][2]
  if abs(x-edge_x)>.3:continue
  shape=full[item['feature']];pt=Point(x,z)
  if not shape.contains(pt) or shape.boundary.distance(pt)<=1:continue
  lon,lat=g.lonlat(x,z);results.append(dict(source_id=item['feature'],wall=item['wall'],kit=item['kit'],lonlat=[float(lon),float(lat)],meters_from_actual_exterior=round(shape.boundary.distance(pt),3)))
 print(fid,len(items),len(results),len({r['wall']for r in results}),len({r['source_id'] for r in results}),results[:1]);pairs.append(dict(district=fid,side=side,num_native_placements=len(items),placements_confirmed_interior_at_boundary=len(results),num_walls=len({r['wall']for r in results}),num_source_components=len({r['source_id'] for r in results}),placements=results))
(city/'north-beach-clipped-facades.json').write_text(json.dumps(dict(method="Read actual native facade batches across one shared district edge. Count anchors parallel to and within 30 cm of the district edge, strictly inside the corresponding unclipped stock OSM footprint and over 1 m from its actual exterior or inner ring.",results=pairs),indent=2)+'\n')
