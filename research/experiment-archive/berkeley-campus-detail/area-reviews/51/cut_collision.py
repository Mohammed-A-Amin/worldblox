"""Run inside Blender to subtract the narrow visual recess from the native proxy."""
import json
from pathlib import Path
import sys

import bpy

path = Path(sys.argv[sys.argv.index("--")+1])
data = json.loads(path.read_bytes())


def object_from_faces(name, vertices, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


shell = object_from_faces("original host", *data["shell"])
cutter = object_from_faces("covered entry void", *data["cutter"])
operation = shell.modifiers.new("visual entry recess", "BOOLEAN")
operation.operation = "DIFFERENCE"
operation.solver = "EXACT"
operation.object = cutter
deps = bpy.context.evaluated_depsgraph_get()
geometry = shell.evaluated_get(deps).to_mesh()
geometry.calc_loop_triangles()
data["result"] = [[list(v.co) for v in geometry.vertices],
                  [list(t.vertices) for t in geometry.loop_triangles]]
path.write_text(json.dumps(data)+"\n")
