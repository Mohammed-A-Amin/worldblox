"""Place the unchanged prototype trees above the full decoded native tile for renders."""

import numpy as np
import trimesh

from audit_native_walls import once, read_manifest
from prototype import BUILD, ROOT, TILE, decode


colors = {"ground":[132,143,111,255], "grass":[92,120,57,255], "brick":[157,118,93,255],
          "concrete":[194,189,170,255], "pavers":[183,165,143,255], "asphalt":[90,90,85,255],
          "w1013163515":[213,200,169,255]}
manifest = read_manifest(BUILD)
origin = np.array(manifest["assembled_origin_east_up_south_m"])
surfaces = decode(once(BUILD), origin, lambda row: row["node"].startswith(TILE + "_")
                  and row["node"].split("_")[2] in colors)
for name, mesh in surfaces.items():
    mesh.apply_translation(-origin)
    mesh.visual.vertex_colors = colors[name.split("_")[2]]
for variant in ("before", "after"):
    scene = trimesh.load_scene(ROOT / f"esplanade-{variant}.glb", process=False)
    _, key = scene.graph["original_ground"]
    scene.delete_geometry([key])
    for name, mesh in surfaces.items():
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(ROOT / f"esplanade-context-{variant}.glb")
