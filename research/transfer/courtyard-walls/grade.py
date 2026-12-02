"""Measure overhead shell coverage inside mapped inner rings in an assembled campus."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon, box

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def grade(base):
    manifest = json.loads((base / "manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"])
    buildings, _, sources = load_map(grid, Path(".cache/osm"))
    assert sources["responses_sha256"] == json.loads((base/"sources.json").read_bytes())["map"]["responses_sha256"]
    origin = np.array(manifest["assembled_origin_east_up_south_m"])[[0, 2]]
    scene = trimesh.load_scene(base / "campus.glb", process=False)
    shells = []
    for name in scene.graph.nodes_geometry:
        if not name.endswith("_building"):
            continue
        transform, key = scene.graph[name]
        mesh = scene.geometry[key]
        assert np.allclose(transform[:3,:3], np.eye(3))
        offset = transform[[0,2],3] + origin
        bounds = mesh.bounds[:,[0,2]] + offset
        shells.append((box(*bounds.ravel()), name, mesh, offset))
    ground = []
    for name in scene.graph.nodes_geometry:
        if name.endswith("_ground"):
            transform, key = scene.graph[name]
            mesh = scene.geometry[key]
            offset = transform[:3,3] + np.array(manifest["assembled_origin_east_up_south_m"])
            bounds = mesh.bounds[:,[0,2]] + offset[[0,2]]
            ground.append((box(*bounds.ravel()),mesh,offset))
    rows = []
    extent = box(0, 0, manifest["width_m"], manifest["height_m"])
    for fid, poly, tags in buildings:
        for i, ring in enumerate(poly.interiors):
            inner = Polygon(ring).buffer(-.5).intersection(extent)
            if inner.is_empty:
                continue
            x0,z0,x1,z1 = inner.bounds
            xy = np.stack(np.meshgrid(np.arange(np.ceil(x0), x1), np.arange(np.ceil(z0), z1)), -1).reshape(-1,2)
            xy = xy[shapely.contains_xy(inner, *xy.T)]
            if not len(xy):
                continue
            owner = np.zeros(len(xy),bool)
            other = owner.copy()
            blockers = {}
            exported = False
            for bounds,name,mesh,offset in shells:
                if not bounds.intersects(inner):
                    continue
                own = "_"+fid+"_" in name
                exported |= own
                hit = np.isfinite(mesh_heights(mesh,xy-offset))
                if own:
                    owner |= hit
                else:
                    other |= hit
                if hit.any():
                    blockers[name]=int(hit.sum())
            # Sample the material boundary from the inner side at pedestrian eye height.
            hole = Polygon(ring)
            stations = []
            directions = []
            for distance in np.arange(.5,ring.length,1.):
                center=np.array(ring.interpolate(distance).coords[0])
                a=np.array(ring.interpolate(distance-.05).coords[0])
                b=np.array(ring.interpolate(min(ring.length,distance+.05)).coords[0])
                delta=b-a
                normal=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)
                if not hole.contains(shapely.Point(center+.02*normal)):
                    normal *= -1
                if extent.contains(shapely.Point(center+.5*normal)) and hole.contains(shapely.Point(center+.5*normal)):
                    stations.append(center+.5*normal)
                    directions.append(-normal)
            stations=np.asarray(stations).reshape(-1,2)
            directions=np.asarray(directions).reshape(-1,2)
            elevation=np.full(len(stations),np.nan)
            for bounds,terrain,offset in ground:
                if bounds.intersects(hole):
                    heights=mesh_heights(terrain,stations-offset[[0,2]])+offset[1]
                    elevation=np.fmax(elevation,heights)
            valid=np.isfinite(elevation)
            starts=np.column_stack((stations[valid,0],elevation[valid]+1.65,stations[valid,1]))
            rays=np.column_stack((directions[valid,0],np.zeros(valid.sum()),directions[valid,1]))
            depths=np.full(len(starts),np.inf)
            if len(starts):
                for bounds,name,mesh,offset in shells:
                    if "_"+fid+"_" not in name or not bounds.intersects(hole):
                        continue
                    transform,_=scene.graph[name]
                    shift=transform[:3,3]+np.array(manifest["assembled_origin_east_up_south_m"])
                    hits, ray_ids, triangles=mesh.ray.intersects_location(starts-shift,rays)
                    distances=np.linalg.norm(hits+shift-starts[ray_ids],axis=1)
                    front=(mesh.face_normals[triangles]*rays[ray_ids]).sum(axis=1)<-.5
                    np.minimum.at(depths,ray_ids[front],distances[front])
            rows.append(dict(eye_height_samples=len(starts), eye_height_wall_hits=int((abs(depths-.5)<.25).sum()),feature=fid,name=tags.get("name"),ring=i,samples=len(xy),owner_exported=exported,
                             owner_hits=int(owner.sum()),other_hits=int(other.sum()),blockers=blockers))
    return dict(assembly=manifest["assembly_sha256"],rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    print(json.dumps(grade(parser.parse_args().base),indent=2))
