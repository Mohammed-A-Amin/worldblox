"""Fill a small reentrant paving gap using its existing perimeter and surface grade."""
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import shapely
from shapely.geometry import Point
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import PALETTE, linear_colors, write_json
from worldblox.grid import Grid
from worldblox.verify import verify

sys.path.append(str(Path(__file__).resolve().parents[1] / 'world-feature-inventory'))
from package_hedges import RoofAssembly, append_mesh, digest


def run(base, out, joint):
    m, quality, sources = [json.loads((base / (k + '.json')).read_bytes()) for k in ('manifest', 'quality', 'sources')]
    point = Point(joint)
    domain = point.buffer(3)
    tile, = [t for t in Grid(m['bounds_wsen'], m['tile_size_m']).tiles() if t.polygon.contains(domain)]
    row, = [t for t in m['tiles'] if t['id'] == tile.key]
    origin = np.asarray(m['assembled_origin_east_up_south_m'])
    offset = origin + row['translation_in_assembled_m']
    scene = trimesh.load_scene(base / row['glb'], process=False)
    names = [n for n in scene.graph.nodes_geometry if re.search(r'_(asphalt|concrete|pavers|brick|stone)_\d+$', n)]
    paved = _world_mesh(scene, names, offset)
    tri = paved.triangles[paved.face_normals[:,1] > .2][:,:,[0,2]]
    nearby = ((tri.max(1) >= domain.bounds[:2]) & (tri.min(1) <= domain.bounds[2:])).all(1)
    cover = shapely.union_all(shapely.polygons(tri[nearby])).intersection(domain)
    added = cover.buffer(.2).buffer(-.2).difference(cover)
    poly, = [p for p in shapely.get_parts(added) if p.area > .005 and p.distance(point) < .025]
    assert poly.area < .5 and not poly.intersects(domain.boundary)
    # Estimate the tangent plane from pavement on all available sides of the void.
    axis = np.arange(-1.5, 1.51, .06)
    xy = joint + np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    xy = xy[shapely.dwithin(shapely.points(xy), poly, .20)]
    heights = mesh_heights(paved, xy)
    xy = xy[np.isfinite(heights)]
    heights = heights[np.isfinite(heights)]
    design = np.c_[xy-joint, np.ones(len(xy))]
    coeff = np.linalg.lstsq(design, heights, rcond=None)[0]
    residual = np.max(abs(design @ coeff - heights))
    assert len(xy) >= 10 and residual < .02
    mesh = trimesh.creation.extrude_polygon(poly.simplify(.0005, preserve_topology=True), .10)
    x, z, h = mesh.vertices.T.copy()
    mesh.vertices = np.c_[x, (x-joint[0])*coeff[0] + (z-joint[1])*coeff[1] + coeff[2]+h-.10, z]
    mesh.fix_normals()
    assert mesh.is_volume
    mesh.visual.vertex_colors = linear_colors(np.tile(PALETTE['asphalt'], (len(x),1)))
    mesh.apply_translation(-offset)
    out.mkdir()
    (out/'tiles').mkdir()
    for name in ('terrain','place_tiles.luau','scale-28m.glb'):
        (out/name).symlink_to((base/name).resolve())
    for t in m['tiles']:
        if t != row:
            (out/t['glb']).symlink_to((base/t['glb']).resolve())
    name = tile.key+'_asphalt_9999'
    for path in ('campus.glb', row['glb']):
        raw = RoofAssembly((base/path).read_bytes())
        assert name not in raw.nodes
        append_mesh(raw, name, mesh, tile.key+'_ground')
        raw.write(out/path)
    row['sha256'] = digest(out/row['glb'])
    row['triangles'] += len(mesh.faces)
    row['meshes'] += 1
    quality['triangles'] += len(mesh.faces)
    quality['mesh_count'] += 1
    m.update(assembly_sha256=digest(out/'campus.glb'), assembly_bytes=(out/'campus.glb').stat().st_size)
    sources['paving_corner_trial'] = dict(joint=joint, area_m2=poly.area, fit_points=len(xy), max_residual_m=residual)
    def camera(dx,dz,above):
        return ([joint[0]+dx, coeff[2]+dx*coeff[0]+dz*coeff[1]+above, joint[1]+dz]-origin).tolist()
    cams = [dict(eye=camera(-.8,-1.25,1.6), target=camera(0,0,0))]
    for key,value in [('sources',sources),('manifest',m),('quality',quality),('cameras',cams)]:
        write_json(out/(key+'.json'),value)
    verify(out)
    print(sources['paving_corner_trial'])


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), list(map(float,sys.argv[3:5])))
