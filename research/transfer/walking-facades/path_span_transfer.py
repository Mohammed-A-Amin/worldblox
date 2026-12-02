"""Transfer the frontage elevation fit to isolated, survey-supported pedestrian spans."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import sys

import numpy as np
import shapely
import trimesh
from shapely.geometry import MultiPoint, box

from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[2] / "berkeley/roof-residuals"))
from assembly import RoofAssembly


def rewrite(src, dest, updates):
    raw = RoofAssembly(src.read_bytes())
    for name, vertices in updates.items():
        prim, = raw.tree["meshes"][raw.nodes[name]["mesh"]]["primitives"]
        assert "NORMAL" not in prim["attributes"] and "TANGENT" not in prim["attributes"]
        raw._append_vec3(prim, "POSITION", vertices)
    raw.write(dest)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def screen_tile(scene, tile, origin, scenery, buildings, survey):
    bounds = box(*tile["bounds_east_south_m"])
    names = scene.graph.nodes_geometry
    terrain = _world_mesh(scene,[tile["id"]+"_ground"],origin)
    lawns = [n for n in names if re.search(r"_grass_\d+$",n)]
    grass = _world_mesh(scene,lawns,origin) if lawns else None
    updates, probes, runs = {}, [], []
    rejected = Counter()
    roads = sorted((scenery.features[i] for i in scenery.index.query(bounds)),key=lambda f:f.id)
    for road in roads:
        if (road.kind!="road" or road.material not in {"asphalt","concrete","brick","pavers"}
                or road.tags.get("highway") not in {"footway","pedestrian","path"}
                or road.tags.get("level","0")!="0" or road.tags.get("layer","0")!="0"
                or any(k in road.tags for k in ("bridge","tunnel","covered","indoor"))):
            continue
        line=road.centerline
        for mid in np.arange(12.,line.length-11.,24.):
            point=line.interpolate(mid)
            if not bounds.buffer(-12).contains(point):continue
            matching=[n for n in names if re.search("_"+road.material+r"_\d+$",n)]
            if len(matching)!=1:continue
            name,=matching
            tf,key=scene.graph[name]
            source=scene.geometry[key]
            assert np.allclose(tf[:3,:3],np.eye(3))
            verts=source.vertices
            world=verts+tf[:3,3]+origin
            xy=world[:,[0,2]]
            close=np.flatnonzero(np.linalg.norm(xy-point.coords[0],axis=1)<12)
            if not len(close):continue
            points=shapely.points(xy[close])
            station=shapely.line_locate_point(line,points)
            weights=np.zeros(len(xy))
            weights[close]=np.clip((9-abs(station-mid))/4,0,1)*shapely.dwithin(road.geometry,points,.002)
            affected=weights>0
            if not affected.any():continue
            faces=source.faces[np.any(affected[source.faces],axis=1)]
            support=MultiPoint(xy[np.unique(faces)]).convex_hull.buffer(.4)
            if not bounds.contains(support) or len(buildings.query(support.buffer(1),predicate="intersects")):
                rejected["building or tile boundary"]+=1;continue
            if any(scenery.features[i].id!=road.id and scenery.features[i].material!="grass"
                   for i in scenery.index.query(support,predicate="intersects")):
                rejected["neighboring mapped feature"]+=1;continue
            if any(support.intersects(r) for r in runs):
                rejected["overlapping edits"]+=1;continue
            # Sample the full affected footprint, including triangles spanning beyond the fit.
            west,north,east,south=support.bounds
            gx,gz=np.meshgrid(np.arange(west,east,.45),np.arange(north,south,.45))
            samples=np.column_stack((gx.ravel(),gz.ravel()))
            samples=samples[shapely.intersects_xy(support,*samples.T)]
            local=trimesh.Trimesh(vertices=world,faces=faces,process=False)
            before=mesh_heights(local,samples)
            valid=np.isfinite(before);samples,before=samples[valid],before[valid]
            if len(before)<24:continue
            obs=survey.observed_ground(*samples.T)
            if np.isfinite(obs).mean()<.75:continue
            under=mesh_heights(terrain,samples)
            if grass is not None:under=np.fmax(under,mesh_heights(grass,samples))
            if not np.isfinite(under).all():continue
            lowering=min(.172,np.quantile(before-under,.0)-.02,np.nanmedian(before-obs))
            if lowering<.05 or np.nanpercentile(before-obs,20)<.05:
                rejected["insufficient ground support"]+=1;continue
            revised=updates.setdefault(name,verts.copy())
            revised[:,1]-=weights*lowering
            runs.append(support)
            probes.append((dict(tile=tile["id"],road=road.id,node=name,station_m=mid,lowering_m=lowering),
                           samples,before,under))
    return updates,probes,rejected


def run(base,out):
    m=json.loads((base/"manifest.json").read_bytes())
    grid=Grid(m["bounds_wsen"],m["tile_size_m"])
    b,s,_=load_map(grid,Path(".cache/osm"),building_passages=True)
    buildings=shapely.STRtree([p for _,p,_ in b]);survey=prepare_survey(grid,Path(".cache/worldblox"))
    out.mkdir();(out/"tiles").mkdir()
    for f in ("terrain","quality.json","sources.json","place_tiles.luau","scale-28m.glb"):
        (out/f).symlink_to((base/f).resolve())
    combined={};rows=[];rejections=Counter();cams=[]
    for t in m["tiles"]:
        path=base/t["glb"];dest=out/t["glb"]
        scene=trimesh.load_scene(path,process=False)
        center=np.array(m["assembled_origin_east_up_south_m"])
        origin=center+t["translation_in_assembled_m"]
        updates,probes,reject=screen_tile(scene,t,origin,s,buildings,survey)
        rejections.update(reject)
        if not updates:dest.symlink_to(path.resolve());continue
        t["sha256"]=rewrite(path,dest,updates);combined.update(updates)
        new=trimesh.load_scene(dest,process=False)
        for row,xy,before,under in probes:
            after=mesh_heights(_world_mesh(new,[row["node"]],origin),xy)
            use=before-after>.003
            assert np.isfinite(after).all() and (after[use]-under[use]).min()>.019
            ref=survey.reference_ground(*xy.T)
            valid=use & np.isfinite(ref)
            row.update(changed_samples=int(use.sum()),older_samples=int(valid.sum()))
            if valid.any():
                row.update(before_mae_m=np.mean(abs(before[valid]-ref[valid])),after_mae_m=np.mean(abs(after[valid]-ref[valid])))
            rows.append(row)
            if len(cams)<2 and valid.sum()>120 and (not cams or cams[0]["tile"]!=t["id"]):
                i=np.argmax(before-after);target=xy[i]
                f=next(f for f in s.features if f.id==row["road"])
                eye=np.array(f.centerline.interpolate(max(0,row["station_m"]-6)).coords[0])
                h=survey.ground(*eye)
                cams.append(dict(tile=t["id"],eye=([eye[0],h+1.65,eye[1]]-center).tolist(),target=([target[0],after[i],target[1]]-center).tolist()))
    assert combined
    assembly=out/m["assembly"]
    m["assembly_sha256"]=rewrite(base/m["assembly"],assembly,combined)
    m["assembly_bytes"]=assembly.stat().st_size
    write_json(out/"manifest.json",m);write_json(out/"cameras.json",cams)
    write_json(out/"path-span-grade.json",dict(rows=rows,rejections=dict(rejections)))
    verify(out)
    print(len(rows),"spans",len(combined),"meshes")

if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
