"""Measure the door leaf relative to its own exported shell and adjacent jambs."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def depths(mesh, origins, normal):
    direction=np.array([-normal[0],0,-normal[1]])
    hits,rays,_=mesh.ray.intersects_location(origins,np.tile(direction,(len(origins),1)),multiple_hits=False)
    result=np.full(len(origins),np.nan)
    result[rays]=2.-(hits-origins[rays])@direction
    return result


def read(folder):
    manifest=json.loads((folder/"manifest.json").read_bytes())
    grid=Grid(manifest["bounds_wsen"],manifest["tile_size_m"])
    _,scenery,_=load_map(grid,Path(".cache/osm"),path_entries=True)
    doors={d.node:d for ds in scenery.entrances.values() for d in ds}
    scene=trimesh.load_scene(folder/"campus.glb",process=False)
    origin=manifest["assembled_origin_east_up_south_m"]
    results=[]
    for feature in manifest["features"]:
        for k,piece in enumerate(feature["pieces"]):
            records=piece.get("mapped_doors",[])
            if not records:continue
            prefix=feature['owner']+'_'+feature['id'].replace(':','_')+'_'+str(k)+'_'
            nodes=[n for n in scene.graph.nodes_geometry if n.startswith(prefix)]
            host=_world_mesh(scene,[n for n in nodes if n.endswith('_building')],origin)
            relief=_world_mesh(scene,[n for n in nodes if n.endswith('_mapped_doors')],origin)
            for record in records:
                door=doors[record['osm_node']]
                offsets=np.array([-.75,-.55,-.30,.30,.55,.75])*door.width
                xy=door.origin+offsets[:,None]*door.axis+2*door.normal
                z=record["threshold_elevation_m"]+door.height*.5
                pts=np.c_[xy[:,0],np.full(len(xy),z),xy[:,1]]
                shell=depths(host,pts,door.normal)
                leaf=depths(relief,pts,door.normal)
                def values(v):return [float(a) if np.isfinite(a) else None for a in v]
                results.append(dict(node=door.node,building=feature['id'],name=feature['name'],
                                    shell_m=values(shell),relief_m=values(leaf),
                                    leaf_to_shell_m=values((leaf-shell)[2:4])))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(read(a.folder),indent=2)+'\n')
