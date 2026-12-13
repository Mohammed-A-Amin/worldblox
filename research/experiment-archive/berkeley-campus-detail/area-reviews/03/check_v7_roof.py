import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
import trimesh
from audit_native_walls import read_manifest,streamed_values
from benchmark_native import once
root=Path('build/berkeley-campus-detail'); sys.path.insert(0,str(root/'area-reviews/47'))
from build_portal import payload_geometry
build=root/'ground-photo-campus-v7-verified'; place=once(build); m=read_manifest(build)
origin=np.asarray(m['assembled_origin_east_up_south_m'])
model=payload_geometry(place,lambda n:'w35894521' in n)
for key,mesh in model.items():
 t=mesh.triangles+origin
 print(key,len(t), np.round(t.reshape(-1,3).min(axis=0),5),np.round(t.reshape(-1,3).max(axis=0),5))
 print('elev',Counter(t[:,:,1].round(3).ravel()).most_common(30))
archive=Path(__file__).parent/'hillside5-roof-candidate.npz'
with np.load(archive) as data:
 v=data['roof_vertices_tile_m']+data['tile_to_region_m']; roof=trimesh.Trimesh(v,data['roof_faces'],process=False)
 edges=roof.edges_unique[np.bincount(roof.edges_unique_inverse)==1]
 print('boundary',roof.vertices[edges].round(5).tolist())
for parts,payload in streamed_values(place,{'LocalFacadePlacements','FacadeBatches'}):
 rows=json.loads(payload)
 if parts[0]=='LocalFacadePlacements': rows=rows['modules']
 for row in rows:
  if row['feature']=='w35894521': print(row['id'],row['kit'],(np.asarray(row['xyz'])+origin).round(5),row.get('heightScale'))
