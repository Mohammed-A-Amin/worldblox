"""Intersect vertical probe rays with triangles embedded in original native road meshes."""
import base64,json,re,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from verify_district_terrain import child,item_name
from worldblox.grid import Grid
city=Path('build/san-francisco-detailed');s=json.loads((city/'selection.json').read_bytes());frame=Grid(s['frame_bounds_wsen'])
rows=json.loads((city/'golden-gate-source-support.json').read_bytes())['rows']
for district in {r['district'] for r in rows}:
 place=city/'districts'/district
 if not (place/'district.json').exists():continue
 r=json.loads((place/'district.json').read_bytes());m=r['meters_per_stud'];drows=[e for e in rows if e['district']==district];targets=np.asarray([frame.project(*e['midpoint_lonlat']) for e in drows]); hits=[[] for e in drows]
 with subprocess.Popen(['zstd','-dcq','--',place/'place.rbxlx.zst'],stdout=subprocess.PIPE) as proc:
  doc=ET.parse(proc.stdout).getroot()
  assert proc.wait()==0
 preview=child(child(doc,'ReplicatedStorage'),'WorldbloxPreview')
 manifest=json.loads(child(preview,'manifest').findtext("Properties/string[@name='Value']")); geo={item_name(e):e for e in child(preview,'Geometry').iterfind('Item')}
 for mesh in manifest['meshes']:
  if not re.match(r'^r\d+_c\d+_(asphalt|concrete|pavers|metal)_',mesh['node']):continue
  buffer=base64.b64decode(''.join(c.findtext("Properties/string[@name='Value']") for c in sorted(geo[mesh['key']].iterfind('Item'),key=item_name)),validate=True)
  counts=mesh['counts'];v=np.frombuffer(buffer,dtype='<f4',count=counts[0]*3).reshape(-1,3)
  suv=((v+mesh['center'])*r['local_to_shared_scale']+r['shared_origin_studs'])*m
  lo=suv.min(axis=0);hi=suv.max(axis=0);q=np.all((targets>=lo[[0,2]]-1e-6)&(targets<=hi[[0,2]]+1e-6),axis=1)
  if not np.any(q):continue
  offset=sum(c*k for c,k in zip(counts,[12,12,8,4]));f=np.frombuffer(buffer,dtype='<u2',offset=offset).reshape(mesh['faces'],3,len(counts))[:,:,0]
  tri=suv[f];a,b,c=tri.transpose(1,0,2);ab=b[:,[0,2]]-a[:,[0,2]];ac=c[:,[0,2]]-a[:,[0,2]];cross=lambda p,v:p[:,0]*v[:,1]-p[:,1]*v[:,0];det=cross(ab,ac);den=np.where(np.abs(det)>1.e-12,det,np.nan)
  for j in np.where(q)[0]:
   ap=targets[j]-a[:,[0,2]];u=cross(ap,ac)/den;v=cross(ab,ap)/den;ok=(u>=-1.e-7)&(v>=-1.e-7)&(u+v<=1.0000001)
   y=a[:,1]+u*(b[:,1]-a[:,1])+v*(c[:,1]-a[:,1]);hits[j].extend((float(h),mesh['node']) for h in y[ok])
 for entry,hh in zip(drows,hits):
  entry['native_road_mesh_heights_m']=sorted([{'height_m':h,'mesh':node} for h,node in hh],key=lambda q:q['height_m'])
  print(entry['district'],entry['way'],hh)
out={'method':'Original stock inputs plus vertical ray tests on decoded native walk-surface triangle positions at the midpoints of clipped Golden Gate motorway segments. Native heights are in the regional EGM2008 frame. Comparison authority reports tidal MLLW.','official_midspan_road_ft_mllw':270.9,'official_reference':'https://www.goldengate.org/bridge/history-research/statistics-data/faqs/','rows':rows}
(city/'golden-gate-native-check.json').write_text(json.dumps(out,indent=2)+'\n')
