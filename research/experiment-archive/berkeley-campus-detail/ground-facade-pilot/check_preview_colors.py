from pathlib import Path
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
p = Path('build/berkeley-campus-detail/ground-facade-pilot/matched-ground-photo-campus-v3-verified/Hearst Mining south.glb')
bpy.ops.import_scene.gltf(filepath=str(p.resolve()))
for ob in bpy.data.objects:
    if ob.type == 'MESH' and ob.data.color_attributes:
        print('COLOR_MATERIAL', ob.name, [m.name for m in ob.data.materials], [(c.name, c.domain, list(c.data[0].color)) for c in ob.data.color_attributes], flush=True)
        for m in ob.data.materials:
            print('COLOR_LINKS', [n.bl_idname for n in m.node_tree.nodes] if m.node_tree else None, flush=True)
