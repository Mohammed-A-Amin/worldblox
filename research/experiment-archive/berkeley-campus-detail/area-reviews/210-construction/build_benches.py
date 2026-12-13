"""Register and transfer source-backed memorial benches into a V20 place copy."""
from hashlib import file_digest
import json
from pathlib import Path
import re
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns
from merge_checked_native import (
    additions, field, folder_body, group_bytes, open_mapping, packed_group, serialized, write_with_edits,
)
from native_doe_north_portico import _native_blob, _verify_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

OUT = Path(__file__).resolve().parent
CAMPUS = OUT.parents[1]
RELEASE = CAMPUS / 'ground-photo-campus-v20-verified'
BASELINE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
PATCH = OUT / BASELINE.name
BASE_SHA256 = '45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94'
CONTROL = OUT.parent / '152/mitchell-monument'
SURVEY = CONTROL / 'CA_AlamedaCo_3_2021.npy'
TILE = 'r02_c05'
OSM = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
BENCH_NODES = dict(northwest=9555501392, southwest=9555501389,
                   southeast=9555501390, northeast=9555501391)
KEY = '210-esplanade-memorial-benches'
PHOTO_2014 = 'https://news.berkeley.edu/2014/09/02/a-splendid-esplanade-major-overhaul-beneath-campanile/'
PHOTO_2024 = 'https://news.berkeley.edu/2024/06/10/retiring-university-carillonist-jeff-davis-reflects-on-the-coolest-job-in-the-world/'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_blob(mapping, row):
    return _native_blob(ET.fromstring(group_bytes(mapping, 'Geometry', row['key'])))


def world_faces(row, blob, origin, scale):
    return (geometry_columns(row, blob)[0].astype(float) + row['center']) * scale + origin


def site_meshes(mapping, rows, center, origin, scale):
    floor, objects = [], []
    for row in rows:
        name = row['node']
        if row['tile'] != TILE and not name.startswith(TILE + '_'):
            continue
        faces = world_faces(row, read_blob(mapping, row), origin, scale)
        horizontal = faces[:, :, [0, 2]]
        inside = ((horizontal.min(1) < center + 7) & (horizontal.max(1) > center - 7)).all(1)
        if not inside.any():
            continue
        local = faces[inside]
        if row.get('walkable') and any(x in name for x in ('_ground', '_brick', '_pavers')):
            floor.extend(local)
        elif not any(x in name.lower() for x in ('foliage', 'bark', 'ginkgo', 'plane-tree')):
            objects.append((name, local))
    all_faces = np.array(floor)
    assert len(all_faces) > 0
    return SimpleNamespace(vertices=all_faces.reshape(-1, 3),
                           faces=np.arange(all_faces.size // 3).reshape(-1, 3)), objects


def fit_benches(survey, fountain):
    along_grid = np.array([.875, .484])
    along_grid /= np.linalg.norm(along_grid)
    across_grid = np.array([-along_grid[1], along_grid[0]])
    for label, seed, axis in (
        ('northwest', [-4.4, -2.65], across_grid),
        ('southeast', [4.3, 2.7], across_grid),
        ('southwest', [-2.2, 4.6], along_grid),
        ('northeast', [2.2, -4.6], along_grid),
    ):
        inward = np.array([-axis[1], axis[0]])
        if inward @ (-np.array(seed)) < 0:
            inward *= -1
        rel = survey[:, :2] - fountain - seed
        u, v, z = rel @ axis, rel @ inward, survey[:, 2]
        # Seat and tall back have separate return bands. The inward cutoff
        # filters adjacent vegetation from the back fit.
        seat = (abs(u) < 1.65) & (abs(v) < .62) & (z >= 98.58) & (z <= 98.86)
        back = (abs(u) < 1.65) & (v > -.54) & (v < -.16) & (z >= 99.25) & (z <= 99.56)
        along = np.quantile(u[seat], [.03, .97])
        back_span = np.ptp(u[back])
        evidence = dict(seat_returns=int(seat.sum()), back_returns=int(back.sum()),
                        back_return_span_m=float(back_span))
        if back.sum() < 20 or back_span < 1.7:
            yield label, None, evidence
            continue
        rear = float(np.median(v[back])) - .04
        front = float(np.quantile(v[seat], .96))
        width = float(np.ptp(along) + .16)
        depth = front - rear
        center = fountain + seed + axis * along.mean() + inward * (front + rear) / 2
        yield label, (center, axis, inward, width, depth), dict(
            **evidence, survey_seat_up_m=float(np.median(z[seat])),
            survey_back_up_m=float(np.quantile(z[back], .95)),
        )


def bench_mesh(fit, evidence, ground, objects):
    center, axis, inward, width, depth = fit
    # Seat front faces the fountain. The back follows its survey return band.
    probes = np.array([[x, y] for x in (-width / 2 + .13, width / 2 - .13)
                       for y in (-depth / 2 + .09, depth / 2 - .09)])
    foot_xy = center + probes[:, :1] * axis + probes[:, 1:] * inward
    feet = mesh_heights(ground, foot_xy)
    assert np.isfinite(feet).all() and np.ptp(feet) < .18, (center, feet)
    grade = float(np.median(feet))
    seat = evidence['survey_seat_up_m'] - grade
    top = evidence['survey_back_up_m'] - grade
    assert .30 < seat < .58 and 1.00 < top < 1.45, (grade, seat, top)

    overlaps = []
    for name, faces in objects:
        flat = faces.reshape(-1, 3)
        delta = flat[:, [0, 2]] - center
        within = ((abs(delta @ axis) < width / 2) & (abs(delta @ inward) < depth / 2)
                  & (flat[:, 1] > grade + .20) & (flat[:, 1] < grade + top + .05))
        if within.any():
            overlaps.append((name, int(within.sum())))
    assert not overlaps, overlaps

    parts, colors = [], []

    def box(x, y, z, dx, dy, dz, color, lean=0):
        body = trimesh.creation.box(extents=[dx, dy, dz])
        vertices = body.vertices.copy()
        vertices[:, 2] -= lean * vertices[:, 1]
        vertices += [x, y, z]
        horizontal = center + vertices[:, :1] * axis + vertices[:, 2:] * inward
        world = np.c_[horizontal[:, 0], vertices[:, 1] + grade, horizontal[:, 1]]
        faces = body.faces if np.linalg.det(np.stack((axis, inward))) > 0 else body.faces[:, ::-1]
        parts.append(world[faces])
        colors.extend([(*color, 255)] * len(faces))

    dark = (93, 57, 38)
    frame = (117, 77, 51)
    slat = (137, 94, 66)
    rear = -depth / 2 + .075
    for (x, z), foot in zip(probes, feet - grade, strict=True):
        leg_top = top - .035 if z < 0 else seat + .22
        box(x, (leg_top + foot - .028) / 2, z, .105, leg_top - foot + .028, .12, frame)
    for z in np.linspace(-depth / 2 + .105, depth / 2 - .06, 5):
        box(0, seat - .031, z, width - .14, .062, .083, slat)
    for x in (-width / 2 + .13, width / 2 - .13):
        box(x, seat - .098, .01, .14, .105, depth - .045, dark)
        box(x, seat + .205, .015, .13, .076, depth - .02, frame)
        box(x, .17, .0, .10, .11, depth - .08, dark)
    box(0, seat + .053, rear + .045, width - .14, .105, .08, frame)
    box(0, top - .046, rear - .017, width, .092, .116, frame)
    slat_low, slat_high = seat + .098, top - .075
    for x in np.linspace(-width / 2 + .25, width / 2 - .25, 18):
        box(x, (slat_low + slat_high) / 2, rear + .015, .063, slat_high - slat_low, .043, slat, lean=.09)
    visible = (np.concatenate(parts), np.array(colors, dtype=np.uint8))
    parts.clear()
    colors.clear()
    box(0, (seat + min(feet) - grade - .035) / 2, 0, width - .15,
        seat - min(feet) + grade + .035, depth - .10, dark)
    collision = (parts[0], np.array(colors, dtype=np.uint8))
    return visible, collision, dict(
        **evidence, center_east_south_m=center.tolist(), axis_east_south=axis.tolist(),
        facing_east_south=inward.tolist(), design_width_m=width, design_depth_m=depth,
        seat_height_m=seat, back_height_m=top, pavement_foot_elevations_m=feet.tolist(),
        existing_object_vertices_inside_bench_envelope=0,
    )


def packed(name, faces, rgba, collision, origin, scale):
    studs = (faces - origin) / scale
    center = studs.mean(axis=(0, 1))
    normals = np.cross(studs[:, 1] - studs[:, 0], studs[:, 2] - studs[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    blob, counts = pack_corners([
        (studs - center, '<f4'), (np.repeat(normals[:, None], 3, axis=1), '<f4'),
        (np.zeros((*studs.shape[:2], 2)), '<f4'),
        (np.repeat(rgba[:, None], 3, axis=1), 'u1'),
    ])
    row = dict(node=name, tile=TILE, key=KEY + '-' + name, chunk=1, center=center.tolist(),
               counts=counts, faces=len(studs), maps={}, doubleSided=False, walkable=collision)
    if collision:
        row['collisionProxy'] = True
    return row, blob


def trim_stock_benches(mapping, metadata, group, origin, scale, map_centers):
    # These three V20 bench seat centers identify the generic wood and metal
    # components. The fourth near (795.606, 322.171) remains in both chunks.
    replacements, evidence = {}, {}
    for material, per_bench in [('wood_12', 24), ('metal_7', 48)]:
        name = TILE + '_' + material
        row = next(row for row in metadata['meshes'] if row['node'] == name)
        blob = read_blob(mapping, row)
        columns = geometry_columns(row, blob)
        world = world_faces(row, blob, origin, scale)
        counts = {}
        remove = np.zeros(len(world), dtype=bool)
        for label, center in map_centers.items():
            match = ((abs(world[:, :, [0, 2]] - center) < [.79, .27]).all(axis=(1, 2))
                     & (world[:, :, 1].min(1) > 98.12) & (world[:, :, 1].max(1) < 99.25))
            assert not (remove & match).any() and match.sum() == per_bench, (name, label, match.sum())
            if label != 'northeast':
                remove |= match
                counts[label] = int(match.sum())
        assert remove.sum() == 3 * per_bench
        kept = [column[~remove] for column in columns]
        blob, sizes = pack_corners(list(zip(kept, ('<f4', '<f4', '<f4', 'u1'))))
        updated = dict(row, counts=sizes, faces=int((~remove).sum()))
        _verify_mesh(updated, blob, metadata)
        put_bytes(group, row['key'], blob)
        replacements[name] = updated, blob, world[~remove]
        evidence[name] = {'removed_faces_by_bench': counts, 'retained_faces': updated['faces'], 'northeast_preserved_faces': per_bench}
        assert all(np.array_equal(a, b) for a, b in zip(geometry_columns(updated, blob), kept))
    return replacements, evidence


def main():
    assert digest(BASELINE) == BASE_SHA256
    manifest = json.loads((RELEASE / 'Rebuilt/geometry/manifest.json').read_text())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scale = manifest['meters_per_stud']
    grid = Grid(manifest['bounds_wsen'])
    mapped = {row['id']: row for row in json.loads(OSM.read_text())['elements']
              if row['type'] == 'node' and row['id'] in BENCH_NODES.values()}
    assert len(mapped) == 4
    map_centers = {}
    for label, node_id in BENCH_NODES.items():
        row = mapped[node_id]
        assert row['tags']['amenity'] == 'bench' and row['tags']['material'] == 'wood'
        map_centers[label] = np.array(grid.project(row['lon'], row['lat']))
    fountain = np.array(json.loads((CONTROL / 'mitchell-fit.json').read_text())
                        ['orb_center_east_south_up_m'][:2])
    tile = next(row for row in manifest['tiles'] if row['id'] == TILE)
    bounds = np.array(tile['bounds_east_south_m'])
    assert (fountain - 7 > bounds[:2]).all() and (fountain + 7 < bounds[2:]).all()
    bench_notes, held, new = {}, {}, {}
    with open_mapping(BASELINE) as baseline:
        start, end, before = field(baseline, 'manifest')
        assert scale == before['metersPerStud'] == .28
        assert not any(KEY in row['key'] for row in before['meshes'])
        ground, objects = site_meshes(baseline, before['meshes'], fountain, origin, scale)
        group = ET.Element('Geometry')
        stock_group = ET.Element('Geometry')
        replacements, stock_notes = trim_stock_benches(baseline, before, stock_group, origin, scale, map_centers)
        objects = [(name, faces) for name, faces in objects if name not in replacements]
        objects.extend((name, item[2]) for name, item in replacements.items())
        for label, fit, evidence in fit_benches(np.load(SURVEY), fountain):
            evidence.update(osm_node=BENCH_NODES[label], osm_east_south_m=map_centers[label].tolist())
            if fit is None:
                held[label] = dict(**evidence, reason='Canopy hides the seat ends and leaves too little back span to register this bench.')
                continue
            visible, collision, notes = bench_mesh(fit, evidence, ground, objects)
            notes['shift_from_osm_m'] = float(np.linalg.norm(fit[0] - map_centers[label]))
            bench_notes[label] = notes
            for proxy, (faces, colors) in ((False, visible), (True, collision)):
                node = ('Collision-' if proxy else '') + f'{TILE}_Mitchell-Memorial-Bench-{label}'
                row, blob = packed(node, faces, colors, proxy, origin, scale)
                _verify_mesh(row, blob, before)
                put_bytes(group, row['key'], blob)
                new[node] = row, blob, faces
        assert len(bench_notes) == 3 and list(held) == ['northeast']
        # Probe the central through-route in the local esplanade grid. Keep a
        # 1.5 m corridor footway around the modeled fountain footprint.
        tower = next(row for row in before['meshes']
                     if row['node'] == TILE + '_w1013163515_landmark_shaft_openings')
        axis = (np.array(tower['center']) * scale + origin)[[0, 2]] - fountain
        axis /= np.linalg.norm(axis)
        lateral = np.array([axis[1], -axis[0]])
        route = np.array([fountain + along * axis + side * lateral
                          for along in np.linspace(-6, 6, 49)
                          for side in np.linspace(-.75, .75, 7)
                          if abs(along) > .55 or abs(side) > .55])
        route_ground = mesh_heights(ground, route)
        assert np.isfinite(route_ground).all()
        for row, _, triangles in new.values():
            mesh = SimpleNamespace(vertices=triangles.reshape(-1, 3),
                                   faces=np.arange(triangles.size // 3).reshape(-1, 3))
            assert not np.isfinite(mesh_heights(mesh, route)).any(), row['node']
        affected = {**new, **replacements}
        rows = [replacements[row['node']][0] if row['node'] in replacements else row
                for row in before['meshes']] + [item[0] for item in new.values()]
        after = dict(before, meshes=rows, triangles=sum(row['faces'] for row in rows))
        insertion = folder_body(baseline, 'Geometry')
        encoded = b''.join(ET.tostring(item) for item in group)
        edits = [(start, end, serialized(after)), (insertion, insertion, encoded)]
        for item, (row, _, _) in zip(stock_group, replacements.values(), strict=True):
            left, right = packed_group(baseline, 'Geometry', row['key'])
            edits.append((left, right, ET.tostring(item)))
        write_with_edits(baseline, PATCH, edits)
        spec = dict(key=KEY, baseline=str(BASELINE), patch=str(PATCH), patch_sha256=digest(PATCH),
                    nodes='^(?:' + '|'.join(re.escape(node) for node in sorted(affected)) + ')$')
        readback = {}
        with open_mapping(PATCH) as patch:
            read_meta = field(patch, 'manifest')[2]
            prior, offset = 0, 0
            for left, right, replacement in sorted(edits, key=lambda edit: edit[:2]):
                assert patch[prior + offset:left + offset] == baseline[prior:left]
                assert patch[left + offset:left + offset + len(replacement)] == replacement
                prior = right
                offset += len(replacement) - (right - left)
            assert patch[prior + offset:] == baseline[prior:]
            assert read_meta == after
            for row in (row for row in read_meta['meshes'] if row['node'] in affected):
                node = row['node']
                blob = read_blob(patch, row)
                _, expected_blob, expected_faces = affected[node]
                decoded = world_faces(row, blob, origin, scale)
                error = float(np.max(abs(decoded - expected_faces)))
                assert blob == expected_blob and error < 1e-6
                if row.get('collisionProxy'):
                    vertices, inverse = np.unique(decoded.reshape(-1, 3), axis=0, return_inverse=True)
                    assert trimesh.Trimesh(vertices, inverse.reshape(-1, 3), process=False).is_volume
                minimum, maximum = decoded.min((0, 1)), decoded.max((0, 1))
                readback[node] = dict(faces=row['faces'], aabb_east_up_south_m=[minimum.tolist(), maximum.tolist()],
                                      max_vertex_error_m=error)
            _, _, _, transfers = additions(dict(before), before, read_meta, baseline, baseline, patch, spec)
            assert {item['node'] for item in transfers} == set(affected) and len(transfers) == len(affected)
    assert digest(BASELINE) == BASE_SHA256
    receipt = dict(
        status='native_mesh_verified', feature_id='w24024507.0', base_sha256=BASE_SHA256,
        merge_spec=spec, merge_transfer=transfers,
        sources=[PHOTO_2014, PHOTO_2024, str(SURVEY), str(CONTROL / 'mitchell-fit.json'), str(OSM)],
        photograph_sha256={name: digest(OUT / name) for name in
                           ('berkeley-news-benches.jpg', 'berkeley-news-benches-2024.jpg')},
        coordinate_frame=dict(tile=TILE, tile_bounds_east_south_m=bounds.tolist(),
                              origin_east_up_south_m=origin.tolist(), meters_per_stud=scale),
        survey_sha256=digest(SURVEY), registered_benches=bench_notes, held_benches=held,
        readback=readback, central_corridor_floor_samples=len(route), bench_hits_in_corridor=0,
        stock_mesh_trims=stock_notes, existing_xml_bytes_changed_outside_scoped_groups_and_manifest=0,
        placements_changed=0,
        limits=['Bench joinery, wood color and fine dimensions use photo proportions. Inscriptions are omitted.',
                'The seat-height collision proxy approximates the footprint. Runtime walking and seating were not tested.',
                'The northeast bench is photo-confirmed and retains its V20 proxy pending a registered full footprint.'],
    )
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    (OUT / 'conversion.json').write_text(json.dumps(dict(after, place=PATCH.name)) + '\n')


if __name__ == '__main__':
    main()
