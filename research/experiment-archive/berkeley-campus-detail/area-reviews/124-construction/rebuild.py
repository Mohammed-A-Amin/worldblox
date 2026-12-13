"""Fit the archived Weill north entrance to the registered v14 facade."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Point, box
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, apply_layout, checksum, field, folder_body, group_bytes,
    index_layout, layout, open_mapping, scoped_ids, serialized, write_with_edits,
)
from probe import B, N, O, P, S, A, coords, once, tri
from worldblox.studio import put_bytes
from worldblox.studio_preview import EXTENT_LIMIT, TRIANGLE_LIMIT, pack_corners

OUT = P / 'area-reviews/124-construction'
DEST = OUT / 'Weill Hall North Entrance Candidate.rbxlx'
PREFIX = 'weill-north-'
NODE_PREFIX = 'r03_c02_w24024679_north_entrance_'
PLACEMENT = 'facade-w24024679-0-2-2-0'
HOST = 'mesh_03535'
APRON = 'mesh_02565'
GROUND = 'mesh_02594'
LEFT, RIGHT = 5.689, 7.349
SILL, HEAD = 71.952, 74.112
BACK, FRONT = -0.132, -0.063


def ray_values(triangles, axes, location):
    x, y = axes
    axis = next(i for i in range(3) if i not in axes)
    hits = []
    for face in triangles:
        xy = face[:, [x, y]]
        if np.any(np.min(xy, axis=0) - 1e-8 > location) or np.any(np.max(xy, axis=0) + 1e-8 < location):
            continue
        matrix = np.vstack((xy.T, np.ones(3)))
        if abs(np.linalg.det(matrix)) > 1e-12:
            weights = np.linalg.solve(matrix, [*location, 1])
            if min(weights) > -1e-7:
                hits.append(float(weights @ face[:, axis]))
    return hits


def solid(lo, hi):
    return trimesh.creation.box(np.subtract(hi, lo),
                                transform=trimesh.transformations.translation_matrix(np.add(lo, hi) / 2))


def make_assembly(ground_heights):
    teal, metal, glass = (62, 83, 81), (145, 145, 132), (50, 66, 72)
    center = (LEFT + RIGHT) / 2
    frame = [
        solid((LEFT - .017, SILL, BACK), (LEFT + .043, HEAD, .009)),
        solid((RIGHT - .043, SILL, BACK), (RIGHT + .017, HEAD, .009)),
        solid((LEFT - .017, HEAD - .063, BACK), (RIGHT + .017, HEAD + .013, .009)),
    ]
    pieces = {'door-surround': [(piece, teal) for piece in frame]}
    for a, b in ((LEFT + .044, center - .008), (center + .008, RIGHT - .044)):
        x = (a + b) / 2
        leaf = box(a, SILL + .013, b, HEAD - .063)
        for height in (SILL + .63, SILL + 1.47):
            opening = Point(x, height).buffer(.294, quad_segs=12)
            leaf = leaf.difference(opening)
            pane = trimesh.creation.extrude_polygon(opening.buffer(.002), .012, engine='earcut')
            pane.apply_translation((0, 0, FRONT - .033))
            pieces.setdefault('porthole-glazing', []).append((pane, glass))
        skin = trimesh.creation.extrude_polygon(leaf, .040, engine='earcut')
        skin.apply_translation((0, 0, FRONT - .040))
        pieces.setdefault('metal-leaves', []).append((skin, metal))
    pull_x = center + .115
    pull = [(pull_x, SILL + 1.13, FRONT), (pull_x, SILL + 1.13, FRONT + .044),
            (pull_x, SILL + .91, FRONT + .044), (pull_x, SILL + .91, FRONT)]
    pieces['pull'] = [(trimesh.creation.cylinder(radius=.010, segment=[a,b], sections=12),
                       (180, 179, 164)) for a,b in zip(pull, pull[1:])]

    # A thin visual saddle reaches the existing concrete with a buried front edge.
    top = np.array([[LEFT, SILL + .002, BACK], [RIGHT, SILL + .002, BACK],
                    [RIGHT, ground_heights[-1] - .002, .085],
                    [LEFT, ground_heights[0] - .002, .085]])
    saddle = solid((LEFT, 0, BACK), (RIGHT, 1, .085))
    for vertex in saddle.vertices:
        corner = top[np.argmin(np.linalg.norm(top[:, [0, 2]] - vertex[[0, 2]], axis=1))]
        vertex[1] = corner[1] - (.043 if vertex[1] == 0 else 0)
    pieces['saddle'] = [(saddle, (124, 119, 107))]
    pieces['sign-frame'] = [(solid((LEFT + .030, HEAD + .025, -.008),
                                   (RIGHT - .030, HEAD + .381, .037)), (184, 176, 147))]
    return pieces


def sign():
    image = Image.new('RGBA', (512, 104), (39, 70, 65, 255))
    draw = ImageDraw.Draw(image)
    font = '/System/Library/Fonts/Supplemental/Arial.ttf'
    for line, size, y in (('Life Sciences Addition', 41, 33), ('North Entrance', 25, 77)):
        draw.text((256, y), line, font=ImageFont.truetype(font, size), anchor='mm',
                  fill=(235, 233, 210, 255))
    a, b = LEFT + .041, RIGHT - .041
    points = np.array([[b, HEAD + .370, .038], [a, HEAD + .370, .038],
                       [a, HEAD + .036, .038], [b, HEAD + .036, .038]])
    indices = [[0, 1, 2], [0, 2, 3]]
    mesh = trimesh.Trimesh(points, indices, process=False)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])[indices]
    return mesh, uv, image


def native(detail, components, uv=None, image_key=None):
    local = np.concatenate([mesh.triangles for mesh, _ in components])
    assert local[:, :, 2].max() <= .08500001 and local[:, :, 2].min() >= BACK - 1e-9
    xy = S + local[..., :1] * A + local[..., 2:] * N
    world = np.stack((xy[..., 0], local[..., 1], xy[..., 1]), axis=-1)
    # Station/up/outward is a reflected coordinate frame.
    world = (world[:, ::-1] - O) / .28
    uv = np.zeros((*world.shape[:2], 2)) if uv is None else uv[:, ::-1]
    corners = world.reshape(-1, 3)
    center = (corners.min(0) + corners.max(0)) / 2
    vectors = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
    assert min(np.linalg.norm(vectors, axis=1)) > 1e-9
    normals = trimesh.unitize(vectors)
    colors = np.concatenate([np.broadcast_to([*rgb, 255], (len(mesh.faces), 3, 4))
                             for mesh, rgb in components])
    # Convert sampled display colors to the preview format's linear COLOR_0.
    srgb = colors[..., :3] / 255
    colors[..., :3] = np.rint(np.where(srgb <= .04045, srgb / 12.92,
                                      ((srgb + .055) / 1.055) ** 2.4) * 255)
    assert len(world) <= TRIANGLE_LIMIT and np.ptp(corners, axis=0).max() <= EXTENT_LIMIT
    attributes = [world - center, np.repeat(normals[:, None], 3, axis=1), uv, colors]
    payload, counts = pack_corners(zip(attributes, ('<f4', '<f4', '<f4', 'u1'), strict=True))
    row = dict(node=NODE_PREFIX + detail, key=PREFIX + detail, tile=None, chunk=1,
               center=center.tolist(), counts=counts, faces=len(world), doubleSided=True,
               walkable=False, maps={'ColorMap': image_key} if image_key else {})
    return row, payload, world


def verify_bytes(base, candidate, edits):
    delta = 0
    offset = 0
    for lo, hi, replacement in sorted(edits):
        for start in range(offset, lo, 4 << 20):
            end = min(start + (4 << 20), lo)
            assert base[start:end] == candidate[start + delta:end + delta]
        assert candidate[lo + delta:lo + delta + len(replacement)] == replacement
        delta += len(replacement) - (hi - lo)
        offset = hi
    for start in range(offset, len(base), 4 << 20):
        end = min(start + (4 << 20), len(base))
        assert base[start:end] == candidate[start + delta:end + delta]
    assert len(candidate) == len(base) + delta


def build():
    base = once(B)
    assert not DEST.exists()
    with open_mapping(base) as source:
        start, end, old = field(source, 'manifest')
        assert old['metersPerStud'] == .28
        rows = {row['key']: row for row in old['meshes']}
        old_layout = index_layout(layout(source))
        entry = old_layout[PLACEMENT][1]
        assert entry['kit'] == 'Inset-GlassEntry' and entry['approachWay'] == 'w1363968752'
        anchor = coords(np.asarray(entry['xyz']) + O)
        assert abs(anchor[0] - (LEFT + RIGHT)/2) < .001
        host, apron, terrain = (tri(source, rows[key]) for key in (HOST, APRON, GROUND))
        for x in (LEFT, RIGHT):
            assert np.min(np.linalg.norm(host.reshape(-1, 3) - [x, HEAD, .001], axis=1)) < .003
        sample_x = np.linspace(LEFT, RIGHT, 7)
        sign_support = [min(ray_values(host, (0, 1), [x, HEAD + y]), key=abs)
                        for x in sample_x for y in (.045, .200, .355)]
        assert max(abs(y) for y in sign_support) < .004
        toe = [max(ray_values(apron, (0, 2), [x, .085])) for x in sample_x]
        back = [max(ray_values(terrain, (0, 2), [x, BACK])) for x in sample_x]
        assert all(.05 < SILL - y < .15 for y in toe + back)
        pieces = make_assembly(toe)
        packed = [native(name, components) for name, components in pieces.items()]
        mesh, uv, image = sign()
        rgba = image.tobytes()
        image_key = hashlib.sha256(str(image.size).encode() + rgba).hexdigest()
        packed.append(native('sign-face', [(mesh, (255, 255, 255))], uv, image_key))
        assert not any(row['key'] in rows for row, _, _ in packed)
        assert image_key not in old['images']
        geometry = ET.Element('Geometry')
        images = ET.Element('Images')
        for row, payload, _ in packed:
            put_bytes(geometry, row['key'], payload)
        put_bytes(images, image_key, rgba)
        manifest = {**old, 'meshes': old['meshes'] + [row for row, _, _ in packed],
                    'images': {**old['images'], image_key: list(image.size)}}
        manifest['triangles'] = sum(row['faces'] for row in manifest['meshes'])
        edits = apply_layout(source, {PLACEMENT: (old_layout[PLACEMENT], None)})
        assert len(edits) == 1
        edits.append((start, end, serialized(manifest)))
        for name, parent in (('Geometry', geometry), ('Images', images)):
            at = folder_body(source, name)
            edits.append((at, at, b''.join(map(ET.tostring, parent))))
        write_with_edits(source, DEST, edits)

        with open_mapping(DEST) as candidate:
            assert field(candidate, 'manifest')[2] == manifest
            expected_change = {PLACEMENT: (old_layout[PLACEMENT], None)}
            assert scoped_ids(old_layout, candidate, '^' + PLACEMENT + '$') == expected_change
            transfer = additions(dict(old, meshes=list(old['meshes']), images=dict(old['images'])),
                                 old, manifest, source, source, candidate,
                                 dict(nodes='^' + NODE_PREFIX, key='weill-north'))
            assert not transfer[0] and len(transfer[1]) == len(packed) and set(transfer[2]) == {image_key}
            assert virtual_blobs(ET.fromstring(b'<Images>' + group_bytes(candidate, 'Images', image_key)
                                              + b'</Images>'))[image_key] == rgba
            max_error = 0
            for row, payload, world in packed:
                group = group_bytes(candidate, 'Geometry', row['key'])
                data = virtual_blobs(ET.fromstring(b'<Geometry>' + group + b'</Geometry>'))[row['key']]
                assert data == payload
                pos, normal, tex, color = geometry_columns(row, data)
                error = np.max(np.abs(pos + row['center'] - world)) * .28
                assert error < .00001 and np.isfinite(tex).all()
                assert np.allclose(np.linalg.norm(normal, axis=-1), 1) and np.all(color[..., 3] == 255)
                max_error = max(max_error, float(error))
            verify_bytes(source, candidate, edits)

    source_photo = OUT / 'odac-entrance.jpg'
    host_node = rows[HOST]['node']
    receipt = dict(
        status='verified_offline_native_candidate', feature='w24024679',
        baseline=str(base.resolve()), baseline_sha256=checksum(base),
        candidate=str(DEST.resolve()), candidate_sha256=checksum(DEST),
        patch=str(DEST.resolve()), patch_sha256=checksum(DEST),
        nodes='^' + NODE_PREFIX, placements='^' + PLACEMENT + '$',
        key='weill-north', affected_node_names=[row['node'] for row, _, _ in packed],
        geometry_keys={row['node']: row['key'] for row, _, _ in packed},
        recipe_keys_removed=[PLACEMENT], image_key=image_key, host_node=host_node,
        host_geometry_key=HOST, collision_node=rows['mesh_00158']['node'],
        sources=[
            dict(url='https://odac.berkeley.edu/wayfinding/campus-buildings/weill-hall',
                 use='identifies the north entrance and both double-door pairs'),
            dict(url='https://odac.berkeley.edu/sites/default/files/buildings-2/buildings-2/Life-Sciences-Addition-Entrance.jpg',
                 local=str(source_photo.resolve()), sha256=checksum(source_photo),
                 use='door construction, materials, porthole proportions and sign transcription'),
            dict(local=str((P/'accessibility-photos/4b2f1f228bcbf5abb8.jpg').resolve()),
                 use='north facade and multi-story atrium context'),
            dict(local=str(Path('build/wall-observability/edges.json').resolve()), feature='w24024679-e0002',
                 use='registered station, wall azimuth and exterior normal'),
            dict(local=str(base.resolve()), use='packed v14 wall, stock doorway and concrete approach control')],
        geometry=dict(edge='w24024679-e0002', station_m=[LEFT, RIGHT], sill_head_navd88_m=[SILL, HEAD],
                      width_m=RIGHT-LEFT, height_m=HEAD-SILL, steel_leaf_front_depth_m=FRONT,
                      porthole_diameter_m=.588, opaque_inset_glazing=True,
                      sign_text=['Life Sciences Addition', 'North Entrance'],
                      triangles={row['key']: row['faces'] for row, _, _ in packed}),
        physical_contact=dict(approach_way=entry['approachWay'], apron_node=rows[APRON]['node'],
                              apron_key=APRON, ground_key=GROUND, concrete_toe_depth_m=.085,
                              apron_sample_stations_m=sample_x.tolist(), concrete_top_navd88_m=toe,
                              rear_ground_top_navd88_m=back, visual_toe_burial_m=.002,
                              sill_above_sampled_apron_m=[SILL-max(toe), SILL-min(toe)],
                              sign_support_wall_rays=len(sign_support), sign_support_depth_range_m=[min(sign_support), max(sign_support)],
                              new_meshes_all_noncolliding=True),
        verification=dict(merge_transfer_preflight='passed', packed_geometry_and_image_readback='passed',
                          largest_position_round_trip_error_m=max_error,
                          unchanged_source_intervals_byte_equal=True,
                          preserved_existing_mesh_payloads=len(old['meshes']),
                          altered_manifest_fields=['meshes','images','triangles']),
        limitations=['One door pair at the registered opening. Photo proportions, hardware and recess depth are approximate.',
                     'Sign matches the archived photo wording. Current signage was not independently verified.',
                     'Second angled door pair, adjacent glazing and upper atrium are held pending survey controls.',
                     'Landing finish is visual. Existing collision, terrain and path payloads are retained. Door passage and ADA grade are unverified.',
                     'Offline verification only. Studio was not opened.'])
    receipt_path = OUT / 'receipt.json'
    temporary = receipt_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(receipt, indent=2) + '\n')
    temporary.replace(receipt_path)
    print(f'{DEST.resolve()}\n{receipt["candidate_sha256"]}\n{len(packed)} verified geometry blocks')


if __name__ == '__main__':
    build()
