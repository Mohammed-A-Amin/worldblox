"""Measure exported support-to-ground separation on a 8x8 grid under each repaired foot."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from bench_feet import first_surface


def grade(base,after,contacts):
    origin=np.array(json.loads((base/"manifest.json").read_bytes())["assembled_origin_east_up_south_m"])
    before=trimesh.load_scene(base/"campus.glb",process=False)
    candidate=trimesh.load_scene(after/"campus.glb",process=False)
    hardware=[]
    for node in candidate.graph.nodes_geometry:
        if node.endswith("_bench_foot_supports"):
            pose,k=candidate.graph[node]
            mesh=candidate.geometry[k].copy()
            mesh.apply_transform(pose)
            hardware.append(mesh)
    hardware=trimesh.util.concatenate(hardware)
    seats={r["ids"][0]:r for r in json.loads(contacts.read_bytes())}
    report=json.loads((after/"bench-foot-grade.json").read_bytes())
    samples=[]
    for a in report["accepted"]:
        seat=seats[a["ids"][0]]
        p=np.array(seat["feet"][a["side"]]);center=p[-1]
        for u in np.linspace(-.9375,.9375,8):
            for v in np.linspace(-.9375,.9375,8):
                x,z=center+u*(p[1]-p[0])/2+v*(p[3]-p[0])/2
                samples.append([x,seat["top"]-.512,z])
    probes=np.array(samples)-origin
    floor=first_surface(before,probes)
    starts=probes.copy();starts[:,1]=floor-.1
    pos,rays,_=hardware.ray.intersects_location(starts,np.tile([0,1,0],(len(starts),1)),multiple_hits=False)
    if len(rays)!=len(probes):
        raise ValueError("Missing underside in serialized hardware")
    residual=pos[:,1]-floor[rays]
    stats=dict(points=len(rays),before_gap_range_m=[float(np.min(probes[:,1]+.002-floor)),float(np.max(probes[:,1]+.002-floor))],
               after_gap_range_m=[float(residual.min()),float(residual.max())],after_within_2cm=int(sum(abs(residual)<=.02)))
    (after/"bench-sole-grade.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("base","after","contacts"):
        p.add_argument(n,type=Path)
    grade(**vars(p.parse_args()))
