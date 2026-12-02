"""Probe a walking render with the same camera and sunlight as walking-detail/render.py."""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

package, view_id, output = sys.argv[sys.argv.index('--') + 1:]
package = Path(package)
view = json.loads((package/'cameras.json').read_text())[int(view_id)]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str((package/'campus.glb').resolve()))
scene = bpy.context.scene
scene.render.resolution_x = 800
scene.render.resolution_y = 520
scene.render.resolution_percentage = 100


def blender_xyz(v):
    return Vector((v[0], -v[2], v[1]))


eye = blender_xyz(view['eye'])
orientation = (blender_xyz(view['target'])-eye).to_track_quat('-Z', 'Y')
bpy.ops.object.camera_add()
camera = bpy.context.object
camera.data.lens = 24
frame = camera.data.view_frame(scene=scene)
left, right = min(v.x for v in frame), max(v.x for v in frame)
bottom, top = min(v.y for v in frame), max(v.y for v in frame)
sun = Euler((.66, -.51, -.3)).to_matrix() @ Vector((0, 0, 1))
deps = bpy.context.evaluated_depsgraph_get()
rows = []
for y in range(60, 510, 10):
    for x in range(30, 780, 10):
        direction = orientation @ Vector((left+(right-left)*(x+.5)/800,
                                          top+(bottom-top)*(y+.5)/520, frame[0].z))
        hit, pt, normal, face_id, obj, _ = scene.ray_cast(deps, eye, direction.normalized())
        if not hit:
            continue
        shadow, obstacle, _, _, blocker, _ = scene.ray_cast(deps, pt+normal*.001, sun, distance=250)
        mesh = obj.data
        poly = mesh.polygons[face_id]
        colors = mesh.color_attributes.active_color
        samples = []
        if colors:
            indices = poly.vertices if colors.domain == 'POINT' else poly.loop_indices
            samples = [[round(v, 4) for v in colors.data[i].color[:3]] for i in indices]
        rows.append(dict(pixel=[x,y], node=obj.name, face=face_id,
                         normal=list(normal), smooth=poly.use_smooth, colors=samples,
                         sun_blocker=blocker.name if shadow else None,
                         blocker_distance_m=(pt-obstacle).length if shadow else None))
Path(output).write_text(json.dumps(rows))
