"""Transfer facade materials and conservative wall detail onto different evidence regimes."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely import Point, orient_polygons
import trimesh

from build_pilot import BENCH, SCALE, package
from realism_study import digest_geometry, house_nodes, matched_views, read, source_hash, tint_shell, world_mesh
from worldblox.architectural_facade import WallFrame, upper_detail
from worldblox.architectural_materials import metric_uv, wall_role
from worldblox.export import store_glb, write_json
from worldblox.facade_support import wall_surface
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.verify import verify


def rotterdam(directory):
    source=directory/"baseline.glb"
    baseline=trimesh.load_scene(source,process=False)
    finished=baseline.copy()
    walls=[node for node in baseline.graph.nodes_geometry if node.endswith("_WallSurface")]
    for node in walls:
        matrix,key=baseline.graph[node]
        finished.delete_geometry([key])
        surface=metric_uv(baseline.geometry[key],"stucco")
        finished.add_geometry(surface,node_name=node,geom_name=key,transform=matrix)
    target=directory/"regional.glb"
    store_glb(finished,target)
    reloaded=trimesh.load_scene(target,process=False)
    for node in baseline.graph.nodes_geometry:
        a,b=world_mesh(baseline,node),world_mesh(reloaded,node)
        np.testing.assert_array_equal(a.triangles,b.triangles)
    centers=np.asarray([world_mesh(baseline,node).centroid for node in walls])
    center=centers.mean(axis=0)
    poses=[dict(id="Street and roofline",eye=((center+[-34,8,-12])/SCALE).tolist(),
                target=(center/SCALE).tolist())]
    turn=directory/"Both"
    package(finished,"Rotterdam - surveyed shell",turn,{},[],poses,source_hash(source))
    record=dict(source_sha256=source_hash(source),evidence="licensed 3DBAG semantic LoD2.2 surveyed reconstruction",
                preserved_building_parts=len(walls),surveyed_faces=int(sum(len(world_mesh(baseline,n).faces)
                                                                           for n in baseline.graph.nodes_geometry)),
                world_triangle_hash=digest_geometry(reloaded),
                measured_surfaces_preserved=True,style_and_finish_status="inferred",
                openings_status="unmodeled without wall observations",
                source_rights="3DBAG by tudelft3d and 3DGI, CC BY 4.0")
    write_json(directory/"results.json",record)
    print("Rotterdam",record,flush=True)


def nairobi(directory,cache):
    source=directory/"source"
    validation=verify(source)
    manifest=read(source/"manifest.json")
    grid=Grid(manifest["bounds_wsen"])
    baseline=trimesh.load_scene(source/"campus.glb",process=False)
    features, _, provenance=load_map(grid,cache/"osm")
    cached=read(source/"sources.json")["map"]["responses_sha256"]
    if provenance["responses_sha256"]!=cached:
        raise ValueError("Nairobi map no longer matches the exported shell")
    origin=np.asarray(manifest["assembled_origin_east_up_south_m"])
    horizontal=origin[[0,2]]
    mapped={fid:(polygon,tags) for fid,polygon,tags in features}
    roles={node:wall_role(tags) for fid,(_,tags) in mapped.items() for node in house_nodes(baseline,fid)}
    fitted=baseline.copy()
    finish_roles={}
    protected=shapely.STRtree([poly for _,poly,_ in features])
    tested=accepted=excluded_at_boundary=0
    view_wall=None
    pieces=BENCH["shell_sections"](baseline,grid,features,include_host_triangles=True)
    for feature,part,poly,tags,top,tile,triangles in pieces:
        coords=np.asarray(orient_polygons(poly).exterior.coords)
        for edge,(a,b) in enumerate(zip(coords[:-1],coords[1:],strict=True)):
            if np.linalg.norm(b-a)<3 or grid.polygon.boundary.distance(Point(*(a+b)/2))<.1:
                continue
            frame=WallFrame.from_edge(a-horizontal,b-horizontal)
            point=Point(*(a+b)/2+frame.outward*.45)
            if len(protected.query(point,predicate="within")):
                continue
            tested+=1
            support=wall_surface(triangles,frame.start,frame.start+frame.along*frame.length)
            if support.is_empty:
                continue
            grade=support.bounds[1]+.25
            bands=upper_detail(frame,support,[(.21,frame.length-.21)],grade,wall_role(tags))
            inside=[]
            for band in bands:
                path=shapely.points(band.vertices[:,[0,2]]+horizontal)
                if bool(shapely.covers(grid.polygon,path).all()):
                    inside.append(band)
                else:
                    excluded_at_boundary+=1
            bands=inside
            if not bands:
                continue
            accepted+=1
            for index,band in enumerate(bands):
                node=f"wall-band-{tile.key}-{feature}-{part}-{edge}-{index}"
                fitted.add_geometry(band,node_name=node,geom_name=node)
                finish_roles[node]=wall_role(tags)
            if view_wall is None or frame.length>view_wall[0].length:
                view_wall=(frame,grade)
    finished=tint_shell(fitted,roles,finish_roles)
    export=directory/"regional.glb"
    store_glb(finished,export)
    reopened=trimesh.load_scene(export,process=False)
    host_keys=set(baseline.graph.nodes_geometry)
    relevant=reopened.copy()
    relevant.delete_geometry([reopened.graph[node][1] for node in finish_roles])
    if digest_geometry(relevant)!=digest_geometry(baseline):
        raise ValueError("The procedural bands or material UVs modified the source shell")
    if view_wall is None:
        raise ValueError("No supported Nairobi wall could be tested")
    frame,grade=view_wall
    poses=matched_views(baseline,frame,frame.length/2,grade+3,min(frame.length,36))
    proxies={node:(baseline.graph[node][0],baseline.geometry[baseline.graph[node][1]]) for node in roles}
    package(finished,"Nairobi - map evidence",directory/"Both",{},[],poses,
            source_hash(source/"manifest.json"),collision_proxies=proxies)
    store=Counter(p["roof_method"] for f in manifest["features"] for p in f["pieces"])
    record=dict(evidence="OpenStreetMap building parts and global elevation and land cover. No facade photos.",
                entrance_geometry="unsupported",map_features=len(manifest["features"]),
                building_nodes=sum(n.endswith("_building") for n in host_keys),
                tagged_parts=sum("building:part" in tags for _,tags in mapped.values()),
                inherited_roof_methods=dict(store),verified_base_meshes=validation["reloaded_meshes"],
                base_scene_geometry_preserved=True,tested_exterior_edges=tested,attached_wall_bands=accepted,
                decorative_meshes_rejected_at_aoi_boundary=excluded_at_boundary,
                decorative_meshes=len(finish_roles),style_and_finish_status="inferred",
                base_triangle_sha256=digest_geometry(baseline))
    write_json(directory/"results.json",record)
    print("Nairobi",record,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",type=Path,default=Path(".cache"))
    args=parser.parse_args()
    rotterdam(args.output/"Rotterdam")
    nairobi(args.output/"Nairobi",args.cache)
