"""Pack two photo-measured silhouettes of Bowles Hall's courtyard arcade."""
from hashlib import file_digest
import json
import re
from xml.etree import ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import Polygon
from PIL import Image, ImageDraw

from merge_checked_native import additions, field, folder_body, open_mapping, serialized, write_with_edits
from native_doe_north_portico import _verify_mesh
from probe import BASE, MANIFEST, M, ORIGIN, OSM, OUT, SCALE, U, V, a, b, corners, local, way
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

BASE_SHA = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
NODE = 'r01_c08_w24025052_courtyard_arcade_silhouettes'
PATCH = OUT / 'Berkeley - Bowles Courtyard Arcade.rbxlx'
KEY = '223-bowles-courtyard-arcade'
COURTYARD = 'r01_c08_w24025052_0_0_0_building-wall-finish'
PHOTO = 'https://www.siegelstrain.com/wp-content/uploads/2026/07/bowles-hall-01.webp'

# Pixel picks on the 557 × 359 crop starting at (825, 358). Each trace
# follows the lower jamb, curve, apex, and opposite jamb at the stone face.
OUTLINES = (
    ((307, 319), (308, 296), (311, 289), (318, 281), (328, 275), (332, 273),
     (340, 275), (350, 280), (358, 287), (362, 295), (364, 314)),
    ((389, 312), (390, 288), (394, 280), (402, 272), (412, 266), (418, 263),
     (427, 265), (438, 270), (446, 277), (450, 286), (453, 307)),
)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def place_outline(trace):
    px, py = np.array(trace).T
    left, right, vanish = 40, 511, -2800
    length = np.linalg.norm(b-a)
    # Planar perspective along the arcade, anchored at the mapped wing returns.
    u = length * (px-left) / (px-vanish) * (right-vanish) / (right-left)
    meters_per_pixel = length * (right-vanish) * (left-vanish) / ((right-left) * (px-vanish)**2)
    sill_line = 319 + (px-307) * (-12 / 146)
    # Set the silhouette on the packed courtyard approach datum. The absolute
    # photo scale is approximate because neither camera calibration nor level
    # survey of the loggia threshold is available.
    h = 131.62 + (sill_line-py) * meters_per_pixel
    h[[0, -1]] = 131.62
    return Polygon(np.c_[u, h])


def triangles(shape):
    return [np.asarray(tri.exterior.coords)[:3] for tri in shapely.constrained_delaunay_triangles(shape).geoms]


def build_geometry(shapes):
    faces, colors = [], []
    for opening in shapes:
        bezel = opening.buffer(.12, join_style=2).difference(opening)
        for shape, depth, rgba in ((opening, .012, (49, 44, 40, 255)),
                                    (bezel, .018, (163, 151, 130, 255))):
            for face in triangles(shape):
                if not shapely.is_ccw(shapely.LinearRing(face)):
                    face = face[::-1]
                xy = a + face[:, :1]*U + depth*V
                faces.append(np.c_[xy[:, 0], face[:, 1], xy[:, 1]])
                colors.append(rgba)
    return np.array(faces), np.array(colors, dtype=np.uint8)


def main():
    assert digest(BASE) == BASE_SHA
    shapes = [place_outline(trace) for trace in OUTLINES]
    faces, colors = build_geometry(shapes)
    studs = (faces - ORIGIN) / SCALE
    center = studs.mean((0, 1))
    normals = np.cross(studs[:, 1]-studs[:, 0], studs[:, 2]-studs[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    assert np.all(normals[:, [0, 2]] @ V > .999)
    blob, counts = pack_corners([(studs-center, '<f4'),
                                (np.repeat(normals[:, None], 3, axis=1), '<f4'),
                                (np.zeros((*studs.shape[:2], 2)), '<f4'),
                                (np.repeat(colors[:, None], 3, axis=1), 'u1')])
    row = dict(node=NODE, tile='r01_c08', key=KEY, chunk=1, center=center.tolist(),
               counts=counts, faces=len(faces), maps={}, doubleSided=False, walkable=False)
    with open_mapping(BASE) as before:
        start, end, prior = field(before, 'manifest')
        existing = next(r for r in prior['meshes'] if r['node'] == COURTYARD)
        coords = local((corners(before, existing)[0] + existing['center'])*SCALE + ORIGIN)
        face_plane = coords[(np.abs(coords[..., 2]) < .008).all(axis=1)]
        polygons = shapely.polygons(face_plane[..., :2])
        wall = shapely.union_all(polygons[shapely.area(polygons) > .000001])
        overlap = [shape.intersection(wall).area / shape.area for shape in shapes]
        assert min(overlap) > .75, overlap
        # No pre-existing projecting wall mesh may occlude the silhouette.
        other = coords[coords[..., 2].max(axis=1) > .011]
        projected = shapely.polygons(other[..., :2])
        protrusions = shapely.union_all(projected[shapely.area(projected) > .000001])
        occlusion = [shape.intersection(protrusions).area / shape.area for shape in shapes]
        assert max(occlusion) < .015, occlusion
        _verify_mesh(row, blob, prior)
        group = ET.Element('Geometry')
        put_bytes(group, KEY, blob)
        insert = folder_body(before, 'Geometry')
        updated = dict(prior, meshes=[*prior['meshes'], row], triangles=prior['triangles']+len(faces))
        edits = [(start, end, serialized(updated)), (insert, insert, ET.tostring(group[0]))]
        write_with_edits(before, PATCH, edits)
        spec = dict(key=KEY, baseline=str(BASE), patch=str(PATCH), patch_sha256=digest(PATCH), nodes='^'+re.escape(NODE)+'$')
        with open_mapping(PATCH) as after:
            meta = field(after, 'manifest')[2]
            assert meta == updated
            offset = previous_end = 0
            for left, right, replacement in sorted(edits):
                assert after[previous_end+offset:left+offset] == before[previous_end:left]
                assert after[left+offset:left+offset+len(replacement)] == replacement
                previous_end = right
                offset += len(replacement) - (right-left)
            assert after[previous_end+offset:] == before[previous_end:]
            got = local((corners(after, meta['meshes'][-1])[0] + row['center'])*SCALE + ORIGIN)
            diff = float(np.max(abs(got-local(faces))))
            assert diff < 1e-6
            _, _, _, transfers = additions(dict(prior), prior, meta, before, before, after, spec)
            assert [item['node'] for item in transfers] == [NODE]
    assert digest(BASE) == BASE_SHA
    image = Image.open(OUT / 'wakely.webp').crop((825, 358, 1382, 717))
    draw = ImageDraw.Draw(image)
    for trace in OUTLINES:
        draw.line((*trace, trace[0]), fill='#5dddfa', width=2)
    image.save(OUT / 'photo-picks.png')
    receipt = dict(status='verified_candidate', merge_spec=spec, merge_transfer=transfers,
                   baseline_sha256=BASE_SHA, source_object='w24025052',
                   coordinate_control=dict(manifest=str(MANIFEST), sha256=digest(MANIFEST),
                                           map=str(OSM), osm_vertex_indices=[11,12,13],
                                           osm_vertex_ids=way['nodes'][11:14],
                                           wall_endpoints_east_south_m=[a.tolist(), b.tolist()],
                                           wall_span_m=float(np.linalg.norm(b-a)),
                                           meters_per_stud=SCALE, origin=ORIGIN.tolist()),
                   photo=dict(url=PHOTO, credit='David Wakely / Siegel & Strain Architects',
                              sha256=digest(OUT/'wakely.webp'), crop_box=[825,358,1382,717],
                              traces=OUTLINES,
                              horizontal_controls_px=[40,511,-2800],
                              cross_reference='https://www.berkeley.edu/wp-content/uploads/2020/11/bowles.jpg'),
                   arches=[dict(bounds_u_up_m=list(poly.bounds), width_m=poly.bounds[2]-poly.bounds[0],
                                 height_m=poly.bounds[3]-poly.bounds[1], area_m2=poly.area,
                                 stock_wall_coverage=coverage, baseline_projecting_occlusion=occ)
                           for poly, coverage, occ in zip(shapes, overlap, occlusion, strict=True)],
                   packed_readback=dict(triangles=len(faces), max_vertex_error_m=diff,
                                        outside_manifest_and_new_group_bytes_changed=0, placements_changed=0),
                   limitations=['Photo-registered visual simulation of two arches on the existing wall. Apertures are represented by shadow silhouettes and the narrow stone surround. Offsets are anti-z-fighting allowances. The approximate front-face dimensions are photo-scaled.',
                                'Opaque baseline wall and native collider are preserved. The visible arch silhouettes confer no access and there was no Studio test.',
                                'Other bays and loggia interior depth are held because photos obscure their full profiles and no measured as-built section was available.'])
    (OUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
