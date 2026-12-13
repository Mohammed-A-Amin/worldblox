"""Independent W13 held-camera numeric projection check. Run from repository root."""
from pathlib import Path
import hashlib,json,sys
import pycolmap
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
H=Path('research/berkeley/giannini-portal-budget')
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
labels=read(H/'fresh-42.json')
assert sha(labels['source_file']) == labels['source_sha256']
reg=read('research/berkeley/giannini-views/construction.json')
rec=pycolmap.Reconstruction('build/giannini-views/colmap/sparse/0')
im=rec.find_image_with_name('frame_00042.jpeg')
cam=rec.cameras[im.camera_id]
proj=im.cam_from_world().matrix()
scale=np.array(labels['dimensions_px'])/np.array([cam.width,cam.height])
R=Path('research/berkeley/giannini-views')
sys.path.insert(0,str(R.resolve()))
from reconstruct import CAMPUS
campus=np.array(read(CAMPUS/'manifest.json')['assembled_origin_east_up_south_m'])
def preview(local):
 source=np.array(local)@np.array(reg['local_axes'])/reg['metric_scale']+reg['point_origin']
 return cam.img_from_cam(source@proj[:,:3].T + proj[:,3])*scale
def grade(arm,corners,file,expected):
 assert sha(file)==expected
 scene=trimesh.load(file,force='scene',process=False)
 coord={}
 for node in scene.graph.nodes_geometry:
  transform,geom=scene.graph[node]
  world=trimesh.transform_points(scene.geometry[geom].vertices,transform)
  coord[node]=(world+campus-reg['world_origin'])@np.array(reg['world_axes']).T
 data={}
 for bay,mark in labels['landmarks'].items():
  node=bay+'-reveals'
  for layer,group in mark.items():
   active=bay in corners and node in coord
   if active:
    delta,idx=cKDTree(coord[node]).query(corners[bay][layer])
    assert np.max(delta)<=3e-5,(node,layer,delta)
    xy=preview(coord[node][idx])
   errors=[];m=0;ref=[];q={}
   for j,k in enumerate(['TL','TR','BR','BL']):
    a=group[k]
    if not a['usable']:continue
    ref.append(a['xy'])
    value=None
    if active:
     value=float(np.linalg.norm(xy[j]-a['xy'])); errors.append(value)
    else: m+=1
    q[k]={'measured_xy':a['xy'],'projected_xy':xy[j].tolist() if active else None,'error_px':value}
   iou=None
   if len(ref)==4 and active:
    p=Polygon(xy); v=Polygon(ref)
    iou=p.intersection(v).area/p.union(v).area
   data[bay+'_'+layer]={'corners':q,'quad_iou_if_fully_measured':iou}
 def summarize(layer):
  xx=[v['error_px'] for name,g in data.items() if name.endswith('_'+layer) for v in g['corners'].values()]
  e=[v for v in xx if v is not None]
  return {'eligible':len(xx),'missing':len(xx)-len(e),'within_5px_including_missing':sum(v<=5 for v in e),'within_4px_including_missing':sum(v<=4 for v in e),'median_px_on_emitted':float(np.median(e)) if e else None,'mean_px_on_emitted':float(np.mean(e)) if e else None,'p90_px_on_emitted':float(np.quantile(e,.9)) if e else None}
 return {'arm':arm,'glb_sha256':expected,'labels_sha256':sha(H/'fresh-42.json'),'camera':42,'mouth':summarize('mouth'),'rear':summarize('rear'),'landmarks':data}
if __name__=='__main__':
 c=read('research/berkeley/giannini-portal/construction.json')
 row=grade('W12 three-view assisted control',c['openings'],'build/giannini-portal/giannini-portal-w06.glb',c['exports']['w06'])
 (H/'fresh-w12-grade.json').write_text(json.dumps(row,indent=2)+'\n')
 print(row['mouth'],row['rear'])
