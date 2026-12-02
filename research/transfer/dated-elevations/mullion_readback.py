"""Trace the exported host at divider locations independently read in the upper pane."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh


def grade(package,checks, horizontal=False):
    meta = json.loads((package/"sources.json").read_bytes())["dated_elevation_trial"]
    manifest = json.loads((package/"manifest.json").read_bytes())
    scene = trimesh.load_scene(package/"campus.glb",process=False)
    record = meta["design_record"]
    nodes = [n for n in scene.graph.nodes_geometry if "_"+record["feature"]+"_" in n]
    host = _world_mesh(scene,nodes,np.asarray(manifest["assembled_origin_east_up_south_m"]))
    output = {}
    for e in record["elevations"]:
        side = e["side"]
        all_rows = [v for v in checks if v["side"] == side]
        ref = "bar_reference" if horizontal else "reference"
        fitted = "bar_fitted" if horizontal else "fitted"
        rows = [v for v in all_rows if v[ref] is not None]
        geometry = meta["facades"][side]
        px_to_m = geometry["length_m"]/(e["right"]-e["left"])
        axis,normal = np.array(geometry["axis"]),np.array(geometry["normal"])
        xx = np.array([v["bar_probe_x" if horizontal else "reference"] for v in rows])
        xy = np.asarray(geometry["left"]) + (xx-e["left"])[:,None]*px_to_m*axis + normal
        yy = np.array([v["bar_reference" if horizontal else "probe_y"] for v in rows])
        height = meta["roof_elevation_m"] - (yy-e["roof_y"])*record["roof_above_east_midpoint_m"]/(e["grade_mid_y"]-e["roof_y"])
        starts = np.column_stack((xy[:,0],height,xy[:,1]))
        dirs = np.tile([-normal[0],0,-normal[1]],(len(rows),1))
        hits, ids, _ = host.ray.intersects_location(starts,dirs,multiple_hits=False)
        depth = 1-np.linalg.norm(starts[ids]-hits,axis=1)
        output[side] = dict(panes=len(all_rows), fit_strip_supported=sum(v[fitted] is not None for v in all_rows),
                            check_strip_supported=len(rows), rays_hit=len(ids),
                            rays_hit_frame=int(np.sum(np.isclose(depth,0.125 if horizontal else 0.10,atol=0.005))))
    return output


if __name__ == "__main__":
    checks = json.loads(Path(sys.argv[1]).read_bytes())
    horizontal = "--horizontal" in sys.argv
    packages = [Path(v) for v in sys.argv[2:] if v != "--horizontal"]
    print(json.dumps({p.name:grade(p,checks,horizontal) for p in packages},indent=2))
