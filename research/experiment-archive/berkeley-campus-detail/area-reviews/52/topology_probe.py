from native import *
from collections import Counter
a=np.load(HERE/"packed-host.npz")
for n in (HOST,HOST+"-wall-finish","Collision-"+HOST):
    orig=a[n]
    for precision in (6,5,4,3):
        t=orig.reshape(-1,3)
        m=trimesh.Trimesh(t,np.arange(len(t)).reshape(-1,3),process=False)
        m.merge_vertices(digits_vertex=precision)
        m.update_faces(m.nondegenerate_faces(height=.0001)&m.unique_faces())
        print(n,precision,len(m.faces),Counter(np.bincount(m.edges_unique_inverse)),m.is_volume)
        if precision==5 and n.startswith("Collision"):
            print(local(m.vertices[m.edges_unique[np.bincount(m.edges_unique_inverse)!=2]]).round(4).tolist()[:30])
