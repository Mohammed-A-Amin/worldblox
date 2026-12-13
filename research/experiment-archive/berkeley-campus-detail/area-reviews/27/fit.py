"""Fit and check only the Physics South skylight's raised clerestory."""
from pathlib import Path
import base64
import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from shapely import Polygon, contains_xy
from trimesh import Trimesh

from benchmark_native import geometry_columns, once
from probe import HERE, footprint_data, inputs
from worldblox.experiment import mesh_heights
from worldblox.survey import HALO

OWNER = 'w874446648'
DETAIL = HERE.parents[1]
AXIS = np.array([.962, -.273])
AXIS /= np.linalg.norm(AXIS)
FRAME = np.array([AXIS, [-AXIS[1], AXIS[0]]])
ANCHOR = np.array([881.8, 313.1])
# The visible envelope of the raised strip delineated on the NAIP orthophoto.
LEFT, RIGHT, NORTH, SOUTH = 2.1, 8.7, 4.7, 18.45
RECTANGLE = np.array([[LEFT, NORTH], [RIGHT, NORTH], [RIGHT, SOUTH], [LEFT, SOUTH]])
OUTLINE = Polygon(RECTANGLE @ FRAME + ANCHOR)


def read_payloads(place, selected):
    """Stream XML and decode only the selected geometry blobs."""
    elements, names, pieces = [], [], {}
    for event, element in ET.iterparse(place, events=('start', 'end')):
        if event == 'start':
            elements.append(element)
            if element.tag == 'Item':
                names.append(None)
            continue
        if element.tag == 'string' and names:
            if element.get('name') == 'Name':
                names[-1] = element.text
            if (element.get('name') == 'Value' and len(names) >= 3
                    and names[-3] == 'Geometry' and names[-2] in selected):
                pieces[names[-1]] = element.text
        if element.tag == 'Item':
            name = names.pop()
            if name in selected and names and names[-1] == 'Geometry':
                yield name, base64.b64decode(''.join(pieces[k] for k in sorted(pieces)), validate=True)
                pieces.clear()
        elements.pop()
        if elements:
            elements[-1].remove(element)


def read_native(folder):
    place = once(folder)
    config = json.loads((place.parent/'conversion.json').read_text())
    manifest = json.loads((folder/'Rebuilt/geometry/manifest.json').read_text())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    owners = ('w874446647', OWNER, 'w24024500.0')
    entries = {entry['key']: entry for entry in config['meshes']
               if any(f'_{k}_' in entry['node'] for k in owners)}
    visible, contact, host = [], [], []
    seen = set()
    for key, payload in read_payloads(place, entries):
        seen.add(key)
        entry = entries[key]
        positions = geometry_columns(entry, payload)[0].astype(float)
        triangles = origin + (positions + entry['center']) * config['metersPerStud']
        if entry.get('collisionProxy'):
            contact.append(triangles)
        else:
            visible.append(triangles)
            if f'_{OWNER}_' in entry['node']:
                host.append(triangles)
    assert seen == entries.keys()
    return mesh(np.concatenate(visible)), mesh(np.concatenate(contact)), mesh(np.concatenate(host)), origin, entries


def mesh(triangles):
    return Trimesh(triangles.reshape(-1, 3), np.arange(triangles.size//3).reshape(-1, 3), process=False)


def predict(u, parameters):
    peak, ridge, west_slope, east_slope = parameters
    return peak - np.maximum((ridge-u)*west_slope, (u-ridge)*east_slope)


def export_patch(visible, origin, parameters):
    _, ridge, _, _ = parameters
    ring = np.array([[LEFT,NORTH], [ridge,NORTH], [RIGHT,NORTH],
                     [RIGHT,SOUTH], [ridge,SOUTH], [LEFT,SOUTH]])
    xy = ring @ FRAME + ANCHOR
    top = np.c_[xy[:, 0], predict(ring[:, 0], parameters), xy[:, 1]]
    # A buried skirt seats the raised cap into the known host. Its bottom samples
    # the existing shell every metre so a chord cannot bridge an intervening dip.
    faces = [top[indices] for indices in ([0,5,4], [0,4,1], [1,4,3], [1,3,2])]
    metal = []
    sample_gaps = []
    contacts = []
    for edge in range(len(top)):
        start, end = top[edge-1], top[edge]
        count = int(np.ceil(np.linalg.norm(end-start))) + 1
        upper = np.linspace(start, end, count)
        host = mesh_heights(visible, upper[:, [0,2]])
        sample_gaps.extend(upper[:,1]-host)
        lower = upper.copy()
        lower[:,1] = np.minimum(host-.25, upper[:,1]-.03)
        for i in range(count-1):
            contacts.extend(np.linspace(lower[i], lower[i+1], 7))
            metal.extend(([upper[i], lower[i], upper[i+1]], [lower[i], lower[i+1], upper[i+1]]))
    assert np.isfinite(sample_gaps).all()
    contacts = np.asarray(contacts)
    contact_depth = mesh_heights(visible, contacts[:, [0,2]])-contacts[:,1]
    assert np.isfinite(contact_depth).all() and np.min(contact_depth) >= .02
    cap, skirt = mesh(np.array(faces)), mesh(np.array(metal))
    from trimesh import Scene
    scene = Scene()
    for name, part, rgba in [('wire_glass', cap, [151,176,169,255]),
                              ('oxidized_copper_skirt', skirt, [99,125,113,255])]:
        part.visual.face_colors = rgba
        scene.add_geometry(part.copy().apply_translation(-origin), node_name=f'{OWNER}_{name}', geom_name=name)
    glb = HERE / 'w874446648-clerestory.glb'
    glb.write_bytes(scene.export(file_type='glb'))
    # Check the serialized triangles, including the assembled-origin transform.
    from trimesh import load_scene
    packed_cap = load_scene(glb, process=False).geometry['wire_glass'].apply_translation(origin)
    return packed_cap, {'edge_probes':len(sample_gaps), 'skirt_bottom_probes':len(contacts), 'unseated':0, 'cap_above_host_min_m':min(sample_gaps),
                        'cap_above_host_max_m':max(sample_gaps), 'buried_skirt_min_depth_m':float(np.min(contact_depth)),
                        'roof_triangles':len(cap.faces), 'skirt_triangles':len(skirt.faces)}


def score(prediction, target):
    error = np.abs(prediction-target)
    return dict(count=len(error), hits=int(np.isfinite(error).sum()),
                mae=float(np.nanmean(error)), p90=float(np.nanquantile(error,.9)))


def main():
    _, _, (primary, holdout) = inputs()
    x, z = np.meshgrid(np.arange(878, 906)+.5, np.arange(307, 338)+.5)
    xy = np.column_stack([x.ravel(), z.ravel()])
    local = (xy-ANCHOR) @ FRAME.T
    inner = contains_xy(OUTLINE.buffer(-.6), *xy.T)
    p, h = [raster[z.astype(int)+HALO, x.astype(int)+HALO].ravel()
            for raster in (primary, holdout)]
    train = inner & np.isfinite(p)
    fit = least_squares(lambda a: predict(local[train,0], a)-p[train],
                        [123.8, 4.7, .35, .35],
                        bounds=([122., 3.5, .1, .1], [125., 6., .8, .8]),
                        loss='soft_l1', f_scale=.17)
    test = inner & np.isfinite(h)
    shapes = footprint_data()
    assert shapes[OWNER][0].covers(OUTLINE)
    assert all(OUTLINE.intersection(shapes[k][0]).area == 0 for k in shapes if k != OWNER)
    rows = {}
    for folder in (Path('build/berkeley-native-p516'), DETAIL/'complete', DETAIL/'refined'):
        if not list(folder.glob('Roblox Studio/**/*.rbxlx')):
            continue
        visible, collision, host_mesh, origin, entries = read_native(folder)
        top = mesh_heights(visible, xy[test])
        rows[folder.name] = {'stock': score(top,h[test]), 'selected_chunks': sorted(
            entry['node'] for entry in entries.values())}
        if folder.name == 'berkeley-native-p516':
            continue
        cap, contact = export_patch(host_mesh, origin, fit.x)
        proposed = mesh_heights(cap, xy[test])
        assert np.max(np.abs(proposed-predict(local[test,0],fit.x))) < 1e-4
        comparison = score(np.maximum(proposed,top),h[test])
        grid = np.array(np.meshgrid(np.arange(LEFT+.05,RIGHT,.125),
                                  np.arange(NORTH+.05,SOUTH,.125))).reshape(2,-1).T @ FRAME+ANCHOR
        host = mesh_heights(visible,grid)
        proxy = mesh_heights(collision,grid)
        height = mesh_heights(cap,grid)
        assert np.isfinite(host).all() and np.isfinite(height).all()
        occlusion = (host >= height-.02)
        assert not occlusion.any()
        assert comparison['p90'] < rows[folder.name]['stock']['p90']
        rows[folder.name].update(candidate=comparison, attachment=contact,
            visibility={'vertical_probes':len(grid), 'occluded_or_within_2cm':int(occlusion.sum()),
                        'minimum_clearance_m':float(np.min(height-host)),
                        'collision_proxy_hits':int(np.isfinite(proxy).sum())},
            assembled_origin_east_up_south_m=origin.tolist())
    result = {'anchor_east_south_m':ANCHOR.tolist(),'local_axes_east_south':FRAME.tolist(),
              'footprint_corners_east_south_m':np.asarray(OUTLINE.exterior.coords).tolist(),
              'peak_m':fit.x[0], 'ridge_u_m':fit.x[1], 'west_slope':fit.x[2], 'east_slope':fit.x[3],
              'training':score(predict(local[train,0],fit.x),p[train]), 'baselines':rows}
    assert 'complete' in rows
    (HERE/'geometry-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
