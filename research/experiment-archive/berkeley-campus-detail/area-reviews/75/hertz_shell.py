"""Build the Hertz gable and lower wings from two airborne passes and a known footprint."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares
import shapely
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.ops import split
import trimesh

from benchmark_native import children_by_name, geometry_columns, once, read
from native_doe_north_portico import _native_blob
from roof_tones import package
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json


HERE = Path(__file__).resolve().parent
FEATURE = 'w24024671'
HOST = 'r03_c06_w24024671_0_0_0_building'
ROOF = HOST + '-roof-finish'
PROXY = 'Collision-' + HOST
PIVOT = np.array([990., 480.])
V = np.array([.15, np.sqrt(1-.15**2)])
LOCAL = np.array([[V[1], V[0]], [-V[0], V[1]]])
EVIDENCE = {
    'exterior_south': 'https://www.berkeley.edu/wp-content/uploads/2024/04/hertz.jpg',
    'accessible_photos': 'https://dac.berkeley.edu/wayfinding/campus-buildings/hertz-hall',
    'architecture': 'https://digicoll.lib.berkeley.edu/record/265182/files/berkeley_space_plan_v2_3.pdf#page=35',
}


def world_xy(local_xy):
    return local_xy @ LOCAL.T + PIVOT


def local_xy(world):
    return (world - PIVOT) @ LOCAL


def gable(parameters, points):
    ridge, twist, height, along, left, right = parameters
    u, v = points.T
    from_ridge = u - (ridge + twist * v)
    return height + along * v - left * np.maximum(-from_ridge, 0) - right * np.maximum(from_ridge, 0)


def measured_samples(fid, period):
    src = Path('.cache/return-roofs-campus') / f'{fid}-{period}.npy'
    samples = np.load(src)
    return samples, checksum(src)


def triangle_plan(corners):
    polys = shapely.polygons(corners[:,:, [0, 2]])
    return shapely.union_all(polys[shapely.area(polys) > 1e-8])


def plane_triangles(poly, extra=None):
    if extra is None:
        return shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    ring = shapely.get_coordinates(shapely.segmentize(poly.boundary, .75))
    points = np.unique(np.vstack([ring, extra]), axis=0)
    faces = shapely.get_parts(shapely.delaunay_triangles(MultiPoint(points)))
    inside = shapely.covers(poly, faces)
    crossing = ~inside & shapely.intersects(poly, faces)
    pieces = []
    for item in shapely.intersection(faces[crossing], poly):
        for part in shapely.get_parts(item):
            if part.geom_type == 'Polygon' and part.area > 1e-7:
                pieces.extend(shapely.get_parts(shapely.constrained_delaunay_triangles(part)))
    return np.r_[faces[inside], pieces]


def roof_mesh(polygons, height):
    clockwise = shapely.orient_polygons(polygons, exterior_cw=True)
    coords = np.array([np.asarray(poly.exterior.coords)[:3] for poly in clockwise if poly.area > 1e-7])
    uv, inverse = np.unique(coords.reshape(-1, 2).round(7), return_inverse=True, axis=0)
    points = world_xy(uv)
    vertices = np.c_[points[:,0], height(uv), points[:,1]]
    result = trimesh.Trimesh(vertices, inverse.reshape(-1, 3), process=False)
    if not (result.face_normals[:,1] > 0).all():
        raise ValueError('Hertz roof must have all its normals pointing upward')
    return result


def score(points, observed, meshes):
    surfaces = [mesh_heights(mesh, points) for mesh in meshes]
    predicted = np.fmax.reduce(surfaces)
    if not np.isfinite(predicted).all():
        raise ValueError(f'Roof misses {np.count_nonzero(~np.isfinite(predicted))} checked cells')
    error = abs(predicted - observed)
    return {'samples': len(error), 'mae_m': float(np.mean(error)), 'p90_m': float(np.quantile(error, .9))}


def boundary_edges(roof):
    counts = np.bincount(roof.edges_unique_inverse)
    return roof.edges_unique[counts == 1]


def volume(roof, floor):
    top = np.asarray(roof.vertices)
    base = top.copy()
    base[:, 1] = floor
    seam = boundary_edges(roof)
    n = len(top)
    surfaces = np.vstack((roof.faces, (roof.faces + n)[:,::-1],
                          np.c_[seam[:,0], seam[:,1], seam[:,1]+n],
                          np.c_[seam[:,0], seam[:,1]+n, seam[:,0]+n]))
    solid = trimesh.Trimesh(np.vstack((top, base)), surfaces, process=True)
    solid.fix_normals()
    if not solid.is_volume:
        raise ValueError('Hertz collider failed the closed volume check')
    return solid


def fit(build):
    manifest = read(build/'Rebuilt/geometry/manifest.json')
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    place = once(build)
    _, payload, _, meta = package(place)
    arrays = children_by_name(payload['Geometry'])
    targets = {row['node']: row for row in meta['meshes'] if row['node'] in {ROOF, PROXY, HOST, HOST+'-wall-finish'}}

    def decode(node):
        row = targets[node]
        buffer = _native_blob(arrays[row['key']])
        corners = geometry_columns(row, buffer)[0].astype(float)
        return (corners + row['center']) * .28 + origin

    old_corners = decode(ROOF)
    old_roof = trimesh.Trimesh(old_corners.reshape(-1,3), np.arange(old_corners.size//3).reshape(-1,3), process=True)
    outline = triangle_plan(old_corners)
    plan = Polygon(local_xy(np.asarray(outline.exterior.coords)))
    floor = float(decode(HOST).min(axis=(0,1))[1])
    a, sha_a = measured_samples(FEATURE, 'primary')
    b, sha_b = measured_samples(FEATURE, 'reference')
    interior = outline.buffer(-.20)
    a = a[shapely.contains_xy(interior, *a[:,:2].T)]
    b = b[shapely.contains_xy(interior, *b[:,:2].T)]
    pa = local_xy(a[:,:2])
    roof_hi = (a[:,2] > 108.0) & (a[:,2] < 115.0)
    wing_lo = (a[:,2] > 101.3) & (a[:,2] < 105.3)
    if roof_hi.sum() < 1400 or wing_lo.sum() < 340:
        raise ValueError('Missing recorded Hertz ridge or wing returns')
    solve = least_squares(lambda p: gable(p, pa[roof_hi]) - a[roof_hi,2],
                          [6., 0., 113.5, 0., .24, .24], loss='soft_l1', f_scale=.11)
    h = solve.x
    if not (5 < h[0] < 8 and .2 < h[4] < .3 and .19 < h[5] < .3):
        raise ValueError(f'Hertz gable hypotheses disagree with the observations: {h}')
    # Separate the low west wing from the continuous high gable. Both flights
    # bracket this joint between the last low and first high roof returns.
    joint = LineString([(-8.65, -29.), (-8.65, 13.), (-7.7, 18.9),
                        (-7.7, 19.12), (-19., 19.12)])
    patches = sorted(shapely.get_parts(split(plan, joint)), key=lambda poly: poly.area, reverse=True)
    upper_plan, lower_plan = patches
    ridge_line = LineString([(h[0]-35*h[1],-35.),(h[0]+35*h[1],35.)])
    left, right = shapely.get_parts(split(upper_plan, ridge_line))
    highs = roof_mesh(np.r_[plane_triangles(left),plane_triangles(right)], lambda uv: gable(h,uv))
    umin, vmin, umax, vmax = lower_plan.bounds
    uu, vv = np.meshgrid(np.arange(np.ceil(umin), umax, .9), np.arange(np.ceil(vmin), vmax, .9))
    uv_grid = np.c_[uu.ravel(), vv.ravel()]
    grid = uv_grid[shapely.contains_xy(lower_plan.buffer(-.32), *uv_grid.T)]
    interp = RBFInterpolator(pa[wing_lo], a[wing_lo,2], smoothing=.15, neighbors=20, kernel='thin_plate_spline')
    lows = roof_mesh(plane_triangles(lower_plan, grid), lambda uv: np.clip(interp(uv), 101.30, 104.95))
    shaped = shapely.union_all([triangle_plan(roof.triangles) for roof in (highs,lows)])
    footprint_drift = float(outline.symmetric_difference(shaped).area)
    if footprint_drift > .006:
        raise ValueError(f'Hertz reconstructed roof plan drifts by {footprint_drift} m²')
    earlier_minus_primary = -.03150177001953125
    held_ground_corrected = b[:,2] - earlier_minus_primary
    old = score(b[:,:2], held_ground_corrected, [old_roof])
    new = score(b[:,:2], held_ground_corrected, [highs,lows])
    if new['mae_m'] > .25 or new['p90_m'] > .45 or new['mae_m'] > .2*old['mae_m']:
        raise ValueError(f'Hertz measured surface does not improve holdout enough: {old}, {new}')
    for roof in (highs,lows):
        volume(roof, floor)
    bundle = HERE/'hertz-measured-roof.npz'
    np.savez_compressed(bundle, upper_vertices=highs.vertices, upper_faces=highs.faces,
                        lower_vertices=lows.vertices, lower_faces=lows.faces)
    result = {
        'feature': FEATURE, 'source_place_sha256': checksum(place),
        'floor_m': floor, 'origin': origin.tolist(), 'roof_parameters': h.tolist(),
        'evidence': EVIDENCE, 'primary_cells_sha256': sha_a, 'reference_cells_sha256': sha_b,
        'fit_cells_by_roof': {'gable': int(roof_hi.sum()), 'wing': int(wing_lo.sum())},
        'independent_roof': {'before': old, 'after': new}, 'footprint_drift_m2': footprint_drift,
        'mesh_triangles': {'gable': len(highs.faces), 'lower_wings': len(lows.faces)},
        'old_buffers': {node: {'faces': row['faces'], 'sha256': __import__('hashlib').sha256(
            _native_blob(arrays[row['key']])).hexdigest()} for node,row in targets.items()},
        'bundle_sha256': checksum(bundle),
    }
    write_json(HERE/'hertz-measured-evidence.json', result)
    print(result['independent_roof'], result['fit_cells_by_roof'], result['mesh_triangles'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('build',type=Path)
    args = cli.parse_args()
    fit(args.build)
