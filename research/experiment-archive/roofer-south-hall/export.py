from pathlib import Path
import json,hashlib
from collections import Counter
from pyproj import Transformer
import numpy as np,trimesh,shapely,mapbox_earcut
from worldblox.grid import Grid
root=Path('build/roofer-south-hall')
metadata,feature=map(json.loads,open(next((root/'proxy').glob('*.jsonl'))))
_,controlfeature=map(json.loads,open(next((root/'unaltered').glob('*.jsonl'))))
transform=metadata['transform']
xyz=np.asarray(feature['vertices'])*transform['scale']+transform['translate']
geometry=feature['CityObjects']['w24024509-0']['geometry'][0];assert geometry['lod']=='2.2' and geometry['type']=='Solid'
faces=[];colors=[];semfaces=Counter();skipped=[]
palette={'RoofSurface':[188,151,99,255],'WallSurface':[155,139,117,255],'GroundSurface':[99,99,99,255]}
for shell_index,shell in enumerate(geometry['boundaries']):
 for surface_index,rings in enumerate(shell):
  label=geometry['semantics']['surfaces'][geometry['semantics']['values'][shell_index][surface_index]]['type'];semfaces[label]+=1
  outer=xyz[rings[0]]-xyz[rings[0][0]];normal=np.cross(outer,np.roll(outer,-1,axis=0)).sum(axis=0);drop=np.argmax(abs(normal));ids=np.concatenate(rings)
  projected=np.delete(xyz[ids]-xyz[ids[0]],drop,axis=1);segments=np.cumsum([len(r) for r in rings],dtype=np.uint32)
  tri=ids[mapbox_earcut.triangulate_float64(projected,segments)].reshape(-1,3)
  if not len(tri):skipped.append(surface_index);continue
  fn=np.cross(xyz[tri[:,1]]-xyz[tri[:,0]],xyz[tri[:,2]]-xyz[tri[:,0]])
  tri[np.dot(fn,normal)<0]=tri[np.dot(fn,normal)<0,::-1]
  faces.extend(tri);colors.extend([palette[label]]*len(tri))
g=Grid();lon,lat=Transformer.from_crs(32610,4326,always_xy=True).transform(xyz[:,0],xyz[:,1]);x,z=g.project(lon,lat)
origin=np.array(json.load(open('build/berkeley/manifest.json'))['assembled_origin_east_up_south_m'])
verts=np.column_stack((x,xyz[:,2],z))-origin
mesh=trimesh.Trimesh(vertices=verts,faces=faces,process=False);mesh.remove_unreferenced_vertices()
pre=mesh.faces.copy()
mesh.fix_normals(multibody=True)
rewound=int(np.any(pre!=mesh.faces,axis=1).sum())
mesh.visual.face_colors=colors
file=root/'south-hall-roofer.glb';scene=trimesh.Scene();scene.add_geometry(mesh,geom_name='south_hall_lod22',node_name='south_hall_lod22');scene.export(file)
loaded=trimesh.load(file,force='mesh',process=False)
np.testing.assert_allclose(loaded.bounds,mesh.bounds,atol=.0001,rtol=0)
report=json.loads((root/'run.json').read_text());report.update({'native_raw_class_run':controlfeature['CityObjects']['w24024509']['attributes'],'native_candidate_run':feature['CityObjects']['w24024509']['attributes'],'semantic_surface_counts':dict(semfaces),'upstream_polygons_without_triangles':skipped,'glb':{'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'triangles':len(loaded.faces),'rewound_triangle_count':rewound,'extents_east_up_south_m':loaded.extents.tolist(),'regional_origin_east_up_south_m':origin.tolist(),'bounds_relative_to_campus_origin_m':loaded.bounds.tolist(),'all_faces_finite':bool(np.isfinite(loaded.vertices).all()),'watertight_using_shared_source_vertices':bool(mesh.is_watertight),'winding_consistent':bool(mesh.is_winding_consistent)}})
(root/'run.json').write_text(json.dumps(report,indent=2)+'\n')
print('counts',semfaces,'skip',skipped,'glb',report['glb'])
