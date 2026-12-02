"""Seat existing stair posts on exported paving where the complete post base is observed."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
import shapely
import trimesh

from package import RoofAssembly, digest, verify, write_json
from stair_transfer import read_heights
from worldblox.grid import Grid
from worldblox.mapdata import _handrail_sides, load_map

PAVING={"brick","concrete","stone","wood","asphalt","pavers","gravel"}


def inventory(base):
    manifest=json.loads((base/"manifest.json").read_bytes())
    grid=Grid(manifest["bounds_wsen"])
    _,scenery,_=load_map(grid,Path(".cache/osm"))
    stairs=[f for f in scenery.features if f.kind=="steps" and _handrail_sides(f.tags)]
    tree=shapely.STRtree([s.geometry for s in stairs])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    found=[]
    for node in sorted(scene.graph.nodes_geometry):
        if "_metal_" not in node:
            continue
        pose,key=scene.graph[node]
        mesh=scene.geometry[key]
        world=mesh.copy()
        world.apply_transform(trimesh.transformations.translation_matrix(manifest["assembled_origin_east_up_south_m"])@pose)
        topology=mesh.copy()
        topology.merge_vertices()
        for faces in trimesh.graph.connected_components(topology.face_adjacency,nodes=np.arange(len(mesh.faces))):
            vertices=np.unique(mesh.faces[faces])
            points=world.vertices[vertices]
            extent=np.ptp(points,axis=0)
            if not (.060 < min(extent[[0,2]]) and max(extent[[0,2]]) < .066 and extent[1]>.65):
                continue
            bottom=points[:,1].min()
            cap=np.isclose(points[:,1],bottom,rtol=0,atol=.0001)
            head=points[:,1].max()
            if not np.all(cap | np.isclose(points[:,1],head,atol=.0001,rtol=0)):
                continue
            xy=points[cap][:,[0,2]]
            center=(xy.min(axis=0)+xy.max(axis=0))/2
            match=tree.query(shapely.Point(center),predicate="within")
            if len(match)==1:
                found.append(dict(node=node,vertices=vertices[cap],xy=xy,center=center,bottom=bottom,
                                  head=head,feature=stairs[match[0]]))
    return scene,found


def measure(base, risers=False):
    scene,posts=inventory(base)
    for material in {post["feature"].material for post in posts} & PAVING:
        selected=[p for p in posts if p["feature"].material==material]
        coords=np.concatenate([p["xy"] for p in selected])
        heights=read_heights(base,coords,{material})
        offset=0
        for post in selected:
            z=heights[offset:offset+len(post["xy"])]
            offset+=len(z)
            if not np.isfinite(z).all():
                continue
            levels=np.sort(z)
            gaps=np.diff(levels)
            split=int(np.argmax(gaps))+1
            edge=(risers and .075<=np.ptp(z)<=.26 and np.ptp(levels[:split])<.025
                  and np.ptp(levels[split:])<.025 and gaps[split-1]>.05)
            if np.ptp(z)<.025 or edge:
                post["edge"]=edge
                post["surface"]=float(z.min())
                post["gap"]=post["bottom"]-post["surface"]
    return scene,posts


def run(base,out,risers=False):
    scene,posts=measure(base,risers)
    eligible=[p for p in posts if "gap" in p and .01<p["gap"]<.75]
    changes={}
    for p in eligible:
        node=p["node"]
        if node not in changes:
            pose,key=scene.graph[node]
            if not np.allclose(pose[:3,:3],np.eye(3)):
                raise ValueError("Expected unrotated tile-local mesh")
            changes[node]=scene.geometry[key].copy()
        changes[node].vertices[p["vertices"],1]-=p["gap"]+.025
    if not changes:
        raise ValueError("No supported post adjustments")
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    m=json.loads((base/"manifest.json").read_bytes())
    assembly=RoofAssembly((out/"campus.glb").read_bytes())
    for t in m["tiles"]:
        owners=[n for n in changes if n.startswith(t["id"]+"_")]
        if not owners:
            continue
        path=out/t["glb"]
        local=RoofAssembly(path.read_bytes())
        for n in owners:
            for raw in (local,assembly):
                prim,=raw.tree["meshes"][raw.nodes[n]["mesh"]]["primitives"]
                # Moving only a horizontal cap preserves cap and vertical tube normals.
                raw._append_vec3(prim,"POSITION",changes[n].vertices)
        local.write(path)
        t["sha256"]=digest(path)
    assembly.write(out/"campus.glb")
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    write_json(out/"manifest.json",m)
    _,after=measure(out,risers)
    def location(p):
        return (p["node"],*p["center"].round(4))
    lookup={location(p):p for p in after}
    rows=[]
    for p in eligible:
        actual=lookup[location(p)]
        if abs(actual["gap"]+.025)>.0001 or abs(actual["head"]-p["head"])>.0001:
            raise ValueError("Serialized post missed its tread or moved its rail joint")
        rows.append(dict(feature=p["feature"].id,node=p["node"],center=p["center"].tolist(),
                         riser_edge=bool(p["edge"]),before_m=p["gap"],after_m=actual["gap"]))
    report=dict(tagged_posts=len(posts),classified_support=sum("gap" in p for p in posts),riser_support=int(sum(p.get("edge",False) for p in posts)),
                changed=len(rows),flights=dict(Counter(r["feature"] for r in rows)),rows=rows)
    sources=json.loads((base/"sources.json").read_bytes())
    sources["stair_post_contacts"]=dict(base_sha256=digest(base/"campus.glb"),changed=len(rows),method="Post base lowered to 25 mm below sampled paving; top preserved.")
    write_json(out/"sources.json",sources)
    write_json(out/"post-contacts.json",report)
    verify(out)
    print({k:v for k,v in report.items() if k not in ("rows","flights")},len(report["flights"]),"flights")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--include-risers",action="store_true")
    args=parser.parse_args()
    run(args.base,args.out,args.include_risers)
