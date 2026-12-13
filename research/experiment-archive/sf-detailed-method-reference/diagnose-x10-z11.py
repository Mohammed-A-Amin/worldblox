import runpy,sys,numpy as np,json
from pathlib import Path
from worldblox import studio_preview as p
path=Path.cwd()/'research/berkeley/accuracy-pilot/rebuild_campus.py';sys.path.insert(0,str(path.parent));old=p.pack_node
def trace(tf,mesh,auth,off,scale,arrays,images,meta,node,tile,**kw):
 try:return old(tf,mesh,auth,off,scale,arrays,images,meta,node,tile,**kw)
 except ValueError:
  normals=np.array(auth.get("vertex_normals",[]));bad=np.where(np.linalg.norm(normals,axis=1)<=1e-12)[0];f=mesh.faces
  print("FAILED NODE",node,mesh.visual.kind,mesh.vertices.shape,f.shape,"invalid",bad[:100], "referenced",np.intersect1d(f,bad)[:100], "min area",mesh.area_faces.min(),"zero area",sum(mesh.area_faces<1e-14),flush=True)
  for b in bad[:4]:
   inds=np.flatnonzero((f==b).any(axis=1));print("BAD",b,mesh.vertices[b],"faces",inds[:20],"adjareas",mesh.area_faces[inds][:20],"adj normals",mesh.face_normals[inds][:20],flush=True)
  np.savez_compressed("build/sf-detailed-method-reference/bad-normals-x10-z11.npz",v=mesh.vertices,f=mesh.faces,vertex_normals=normals)
  raise
p.pack_node=trace;sys.argv=[str(path),*sys.argv[1:]];runpy.run_path(str(path),run_name="__main__")
