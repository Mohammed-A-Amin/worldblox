"""Check the archived courtyard ledge and independent band observations against V21."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, once, read
from merge_checked_native import field, group_bytes, open_mapping
from native_doe_north_portico import _native_blob
from native_surveyed_eaves import from_triangles, points
from surveyed_crossings import checksum
from worldblox.export import write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BUILD = HERE.parent.parent
BASELINE = BUILD / 'ground-photo-campus-v21-verified'
EXACT_SHA = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
EDGE_ID = 'w24025037-e0001'
NODE_PREFIX = 'r02_c06_w24025037'
ARCHIVE = ROOT / 'build/campus-transferred-wall-ledges/tiles/r02_c06.glb'
CONTROLS = ROOT / 'build/wall-observability'


def extents(values):
    return [float(values.min()), float(values.max())]


def main():
    place = once(BASELINE)
    assert checksum(place) == EXACT_SHA
    controls = BASELINE / 'Rebuilt/geometry/manifest.json'
    frame = read(controls)
    scale = frame['meters_per_stud']
    origin = np.array(frame['assembled_origin_east_up_south_m'])
    tile, = (row for row in frame['tiles'] if row['id'] == 'r02_c06')
    edge = read(CONTROLS / 'edges.json')['features'][EDGE_ID]
    ledge = trimesh.load_scene(ARCHIVE, process=False)
    transform, key = ledge.graph[f'{NODE_PREFIX}_e0001_transfer_ledge']
    ledge = ledge.geometry[key].copy().apply_transform(transform)
    ledge.apply_translation(origin + tile['translation_in_assembled_m'])
    horizontal = ledge.vertices[:, [0, 2]] - edge['start']
    station = horizontal @ edge['axis']
    outward = horizontal @ edge['outward']

    with open_mapping(place) as source:
        native = field(source, 'manifest')[2]
        assert native['metersPerStud'] == scale == .28
        assert read(place.with_name('conversion.json')) == {'place': place.name, **native}
        host_rows = [row for row in native['meshes']
                     if row['node'].startswith(NODE_PREFIX) and row['node'].endswith(('-wall-finish', '-roof-finish'))]
        assert len(host_rows) == 2
        assert any(row['node'] == f'{NODE_PREFIX}_e0002_transfer_ledge' for row in native['meshes'])
        assert not any(row['node'] == f'{NODE_PREFIX}_e0001_transfer_ledge' for row in native['meshes'])
        host_triangles = []
        for row in host_rows:
            geometry = ET.fromstring(group_bytes(source, 'Geometry', row['key']))
            corners = geometry_columns(row, _native_blob(geometry))[0]
            host_triangles.append((corners + row['center']) * scale + origin)
    host = from_triangles(np.concatenate(host_triangles))

    stations = np.linspace(station.min() + .05, station.max() - .05, 31)
    depth = np.full_like(stations, outward.min())
    y = np.full_like(stations, ledge.vertices[:, 1].min())
    seams = points(edge, stations, depth, y)
    _, gaps, _ = trimesh.proximity.closest_point(host, seams)

    photo_area = HERE.parent / '60'
    band = {}
    for flight in ('CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'):
        file = photo_area / f'{flight}-gilman-east.npz'
        with np.load(file) as array:
            s, d, z = (array[name] for name in ('along', 'across', 'elev'))
        band_mask = (s >= 12) & (s <= 44) & (d >= .75) & (d <= 2) & (z >= 116.55) & (z <= 116.75)
        band[flight] = {
            'input_sha256': checksum(file), 'points_in_slice': int(band_mask.sum()),
            'occupied_two_m_bins': int(np.unique(np.floor(s[band_mask] / 2)).size),
            'elevation_p10_p50_p90_m': np.percentile(z[band_mask], [10, 50, 90]).tolist(),
            'outward_p10_p50_p90_m': np.percentile(d[band_mask], [10, 50, 90]).tolist(),
        }
    band_stations = np.linspace(12.05, 43.95, 64)
    ring = points(edge, band_stations, np.full_like(band_stations, 2.0),
                  np.full_like(band_stations, 116.67))
    dx, dz = edge['outward']
    hits, ids, _ = host.ray.intersects_location(ring, np.tile([-dx, 0, -dz], (len(ring), 1)), multiple_hits=False)
    assert len(ids) == len(band_stations)
    native_depth = (hits[:, [0, 2]] - edge['start']) @ edge['outward']

    result = {
        'status': 'hold', 'feature_id': 'w24025037',
        'baseline': str(place), 'baseline_sha256': EXACT_SHA,
        'coordinate_controls': str(controls), 'coordinate_controls_sha256': checksum(controls),
        'native_hosts': [row['node'] for row in host_rows],
        'archived_east_ledge': {
            'archive': str(ARCHIVE), 'sha256': checksum(ARCHIVE), 'edge': EDGE_ID,
            'station_extent_m': extents(station), 'outward_extent_m': extents(outward),
            'elevation_extent_m': extents(ledge.vertices[:, 1]),
            'attachment_probe_count': len(gaps), 'underside_to_native_gap_range_m': extents(gaps),
        },
        'intermediate_band_screen': {
            'station_slice_m': [12, 44], 'outward_slice_m': [.75, 2],
            'elevation_slice_m': [116.55, 116.75], 'flights': band,
            'native_wall_probe_count': len(ids),
            'native_wall_outward_extent_in_probe_span_m': extents(native_depth),
        },
        'door_registration': read(photo_area / 'historical-and-survey-controls.json')['metrics'],
        'photo': {
            'url': 'https://odac.berkeley.edu/sites/default/files/buildings-1_0/buildings-1/Gilman-Building.jpg',
            'sha256': checksum(photo_area / 'gilman-original-Building.jpg'),
        },
        'decision': [
            'The archived upper ledge does not meet the verified wall or roof at its inward underside.',
            'The intermediate band has independent elevation support, but the observed outward offsets and existing wall require a separately registered face and section before modeling the moulding.',
            'The two east-door camera fits disagree at their shared jamb and threshold. No placement is accepted.',
        ],
        'native_candidate': None,
    }
    assert gaps.min() > .20
    assert max(abs(native_depth)) < .02
    assert all(flight['points_in_slice'] > 25 for flight in band.values())
    write_json(HERE / 'receipt.json', result)


if __name__ == '__main__':
    main()
