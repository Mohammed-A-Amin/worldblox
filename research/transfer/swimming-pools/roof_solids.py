"""Test whether native roof planes can recover the envelope of an invalid Roofer solid."""
import argparse
import json
from pathlib import Path
import shutil

import manifold3d as mf
import numpy as np
import shapely
import trimesh
from pyproj import Transformer

from research.berkeley.roofer.assemble import glb, textured_native
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def reconstruct(path, grid, baseline, tolerance):
    floor = baseline.bounds[0,1] - .01
    header, feature = map(json.loads, path.read_text().splitlines())
    transform = header["transform"]
    xyz = np.asarray(feature["vertices"]) * transform["scale"] + transform["translate"]
    lonlat = Transformer.from_crs(32610, 4326, always_xy=True).transform(*xyz[:,:2].T)
    xy = np.column_stack(grid.project(*lonlat))
    origin = xy.mean(axis=0)
    xy -= origin
    heights = xyz[:,2] - floor
    pieces = []
    for obj in feature["CityObjects"].values():
        for geom in obj.get("geometry", []):
            if geom["type"] != "Solid" or geom["lod"] != "2.2":
                continue
            semantics = geom["semantics"]
            for shell, labels in zip(geom["boundaries"], semantics["values"], strict=True):
                for rings, label in zip(shell, labels, strict=True):
                    if semantics["surfaces"][label]["type"] != "RoofSurface":
                        continue
                    ids = np.concatenate(rings)
                    design = np.column_stack([xy[ids], np.ones(len(ids))])
                    plane, _, rank, _ = np.linalg.lstsq(design, heights[ids], rcond=None)
                    if rank < 3 or np.max(abs(design @ plane - heights[ids])) > .05:
                        raise ValueError("Unusable native plane")
                    cross = mf.CrossSection([xy[r] for r in rings], mf.FillRule.EvenOdd)
                    normal = np.array([*plane[:2], -1.])
                    solid = cross.extrude(float(heights.max()+1)).trim_by_plane(normal, -plane[2]/np.linalg.norm(normal))
                    pieces.append(solid)
    solid = mf.Manifold.batch_boolean(pieces, mf.OpType.Add)
    # Use the previous roof only where Roofer supplied no overhead face.
    occupied = solid.slice(.001)
    fillers = []
    for triangle in baseline.triangles[baseline.face_normals[:,1] > 1e-8]:
        vertices = triangle[:,[0,2]] - origin
        missing = mf.CrossSection([vertices], mf.FillRule.EvenOdd) - occupied
        if missing.area() < 1e-8:
            continue
        plane = np.linalg.solve(np.column_stack([vertices, np.ones(3)]),triangle[:,1]-floor)
        normal = np.array([*plane[:2], -1.])
        wedge = missing.extrude(float(max(heights.max(),triangle[:,1].max()-floor)+1))
        fillers.append(wedge.trim_by_plane(normal,-plane[2]/np.linalg.norm(normal)))
    solid = mf.Manifold.batch_boolean([solid,*fillers],mf.OpType.Add)
    if tolerance:
        solid = solid.simplify(tolerance)
    data = solid.to_mesh64()
    pts = np.asarray(data.vert_properties)[:,:3] + [*origin,floor]
    mesh = trimesh.Trimesh(pts[:,[0,2,1]], data.tri_verts[:,::-1], process=False)
    return mesh, len(pieces)


def run(args):
    m = json.loads((args.base/'manifest.json').read_bytes())
    grid = Grid(m['bounds_wsen'])
    buildings, _, _ = load_map(grid, Path('.cache/osm'))
    poly = next(p for fid,p,tags in buildings if fid == args.feature)
    scene = trimesh.load_scene(args.base/'campus.glb',process=False)
    name, = [n for n in scene.graph.nodes_geometry if '_'+args.feature+'_' in n and n.endswith('_building')]
    transform,key = scene.graph[name]
    original = scene.geometry[key]
    origin = np.array(m['assembled_origin_east_up_south_m']) + transform[:3,3]
    baseline = original.copy()
    baseline.apply_translation(origin)
    survey = prepare_survey(grid, Path('.cache/worldblox'))
    if args.terraces:
        from terraces import terraces
        mesh, planes = terraces(baseline, survey, poly, args.native if args.sections else None, grid, origin if args.check_sections else None, args.inset, args.shallow)
    else:
        mesh, planes = reconstruct(args.native,grid,baseline,args.simplify)
    if args.conform:
        from conforming import conforming
        mesh = conforming(baseline, mesh, survey, poly, args.conform == "supported")
    xy, surface = survey.surface_observations(poly.bounds)
    xy = xy[shapely.contains_xy(poly.buffer(-.4), *xy.T)]
    ref = survey.reference_surface(*xy.T)
    metrics = dict(planes=planes, triangles=len(mesh.faces),volume=mesh.is_volume,watertight=mesh.is_watertight)
    for kind, model in [('before',baseline),('after',mesh)]:
        h = mesh_heights(model,xy)
        errors = abs(ref-h)
        metrics[kind] = dict(pairs=int(np.isfinite(errors).sum()), mae=float(np.nanmean(errors)), p90=float(np.nanpercentile(errors,90)))
    args.out.mkdir()
    (args.out/'grade.json').write_text(json.dumps(metrics,indent=2))
    print(metrics,flush=True)
    mesh.apply_translation(-origin)
    if args.terraces:
        # GLB serializes tile-local coordinates as float32. Weld and remove faces
        # that collapse in that exact representation before assigning triangle UVs.
        mesh.vertices = mesh.vertices.astype(np.float32).astype(float)
        mesh.merge_vertices()
        mesh.update_faces(mesh.nondegenerate_faces(height=1e-8))
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        if not mesh.is_volume:
            mesh.export(args.out/"failed-local.ply")
            raise ValueError("Terrace envelope failed tile-local float32 closure")
    native = textured_native(original,mesh)
    if args.wall_finish:
        sides = original.faces[original.face_normals[:,1] <= 1e-8]
        swatch, = np.unique(original.visual.uv[sides].reshape(-1,2),axis=0)
        steep = (mesh.face_normals[:,1] > 1e-8) & (mesh.face_normals[:,1] < np.cos(np.deg2rad(70)))
        native.visual.uv[np.repeat(steep,3)] = swatch
    tree, binary = glb.GLB_TOOLS['read_glb'](args.base/'campus.glb')
    binary = bytearray(binary)
    node = next(n for n in tree['nodes'] if n.get('name') == name)
    attrs = tree["meshes"][node["mesh"]]["primitives"][0]["attributes"]
    if set(attrs) == {"POSITION","TEXCOORD_0"}:
        attrs["NORMAL"] = attrs["POSITION"]  # replaced by the writer below
    glb.replace_ground(tree,binary,node,native)
    tree['buffers'][0]['byteLength']=len(binary)
    (args.out/'campus.glb').write_bytes(glb.GLB_TOOLS['wire_glb'](tree,binary))
    shutil.copyfile(args.base/'cameras.json',args.out/'cameras.json')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for k in ['base','native','out']:p.add_argument(k,type=Path)
    p.add_argument('feature')
    p.add_argument('--check-sections',action='store_true')
    p.add_argument('--shallow',choices=['local','foundation'],nargs='?',const='local')
    p.add_argument('--inset',type=float,default=.04)
    p.add_argument('--sections',action='store_true')
    p.add_argument('--terraces',action='store_true')
    p.add_argument('--wall-finish',action='store_true')
    p.add_argument('--conform',choices=['all','supported'])
    p.add_argument('--simplify',type=float,default=0)
    run(p.parse_args())
