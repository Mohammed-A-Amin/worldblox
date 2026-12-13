"""Read south frontage survey strips and the matching native mesh payloads."""
import base64
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EDGES = json.loads((ROOT / 'build/wall-observability/edges.json').read_text())['features']
REFINED = ROOT / 'build/berkeley-campus-detail/refined'
sys.path.insert(0, str(ROOT / 'research/berkeley/accuracy-pilot'))
from benchmark_native import geometry_columns, once


def native_meshes():
    place = once(REFINED)
    schema = json.loads((place.parent / 'conversion.json').read_text())
    manifest = json.loads((REFINED / 'Rebuilt/geometry/manifest.json').read_text())
    origin = manifest['assembled_origin_east_up_south_m']
    selected = {item['key']: item for item in schema['meshes']
                if any(x in item['node'] for x in ('_r94099_', '_r7981332_'))}
    parsed = ET.parse(place)
    values = {}
    for item in parsed.iter('Item'):
        key = item.findtext('Properties/string[@name="Name"]')
        if key not in selected:
            continue
        pieces = sorted((child.findtext('Properties/string[@name="Name"]'),
                         child.findtext('Properties/string[@name="Value"]'))
                        for child in item.findall('Item'))
        if not pieces or any(value is None for _, value in pieces):
            continue
        info = selected[key]
        payload = base64.b64decode(''.join(value for _, value in pieces), validate=True)
        points = geometry_columns(info, payload)[0].astype(float)
        values[info['node']] = (points + info['center']) * schema['metersPerStud'] + origin
    assert len(values) == len(selected), (len(values), len(selected))
    return values


def edge_coordinates(points, edge):
    xy = points[..., [0, 2]] - edge['start']
    return np.stack((xy @ edge['axis'], points[..., 1], xy @ edge['outward']), axis=-1)


def valley_strip(flight):
    parts = []
    edge = EDGES['r94099-e0019']
    for index in (3, 4):
        path = ROOT / f'build/facade-strips/valley-wide-{flight}-{index}.npz'
        with np.load(path) as data:
            xy = data['a'] + data['st'][:, None] * data['d'] + data['side'][:, None] * data['v']
            parts.append(edge_coordinates(np.column_stack((xy[:, 0], data['z'], xy[:, 1])), edge))
    return np.unique(np.concatenate(parts), axis=0)


def plot_survey():
    image = Image.new('RGB', (1200, 840), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    for y, label in ((0, 'Primary flight'), (420, 'Comparison flight')):
        draw.text((40, y), label + ' | station and elevation in metres | red increases outward', fill='white')
    scale = 23
    for flight in (0, 1):
        baseline = 403 + 420 * flight
        for s, z, d in sorted(valley_strip(flight), key=lambda p: p[2]):
            if not (29 < s < 81 and 70 < z < 100 and -3.5 <= d < 2):
                continue
            x, y = (s - 29) * scale, baseline - (z - 70) * 13
            draw.point((x, y), fill=(int(np.clip((d + 3.5) * 48, 0, 255)), 200, 240))
        for station in range(30, 81, 2):
            draw.text(((station - 29) * scale, baseline), str(station), fill='white')
        for z in range(70, 101, 2):
            draw.text((0, baseline - (z - 70) * 13), str(z), fill='white')
    image.save(HERE / 'valley-south-survey.png')


if __name__ == '__main__':
    plot_survey()
    for name, triangles in native_meshes().items():
        edge = EDGES['r94099-e0019' if '_r94099_' in name else 'w1410826203-e0007']
        coordinates = edge_coordinates(triangles, edge).reshape(-1, 3)
        print(name, len(triangles), coordinates.min(axis=0).round(3),
              coordinates.max(axis=0).round(3))
