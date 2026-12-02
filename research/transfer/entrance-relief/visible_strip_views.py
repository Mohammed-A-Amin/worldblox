import bpy,json,sys
from mathutils import Vector
from pathlib import Path
root,base=map(Path,sys.argv[sys.argv.index('--')+1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str((base/'campus.glb').resolve()))
scene=bpy.context.scene;graph=bpy.context.evaluated_depsgraph_get()
def vec(a):return Vector((a[0],-a[2],a[1]))
out=[]
for r in json.loads((root/'route-cameras.json').read_bytes()):
    best=None
    for eye in r['cameras']:
        p=vec(eye);seen=[]
        # A camera inside a roof or canopy can see selected vertices from below yet render black.
        if scene.ray_cast(graph,p,Vector((0,0,1)),distance=120)[0]:continue
        ground=scene.ray_cast(graph,p,Vector((0,0,-1)),distance=4)
        if not ground[0] or ground[2].z<.25:continue
        for target in r['targets']:
            q=vec(target);ray=q-p
            hit,loc,_,_,obj,_=scene.ray_cast(graph,p,ray.normalized(),distance=ray.length+1)
            if not hit or (obj.name==r['node'] and (loc-q).length<.75):seen.append(target)
        if not seen:continue
        center=[sum(t[i] for t in seen)/len(seen) for i in range(3)]
        score=len(seen)/(vec(center)-p).length**.5
        if best is None or score>best[0]:best=(score,dict(name=r['name'],eye=eye,target=center,visible=len(seen),tested=len(r['targets'])))
    if best:out.append(best[1])
(root/'route-cameras-selected.json').write_text(json.dumps(out,indent=2))
(root/'cameras.json').write_text(json.dumps(out))
