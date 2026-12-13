"""Read back the native north end and compare it with the cached metric roof scan."""
from hashlib import file_digest
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns, once, read, virtual_blobs
from merge_checked_native import field, group_bytes, open_mapping

OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / 'ground-photo-campus-v21-verified'
BASELINE = once(RELEASE)
BASE_HASH = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
SCAN = Path('build/south-hall-roof-study/scan.npz')
ARCHIVE = Path('build/south-hall-elevation-references/cr346.jpg')
PREFIX = 'r03_c05_w24024509_landmark_'
SUFFIXES = (
    'masonry_wall_11', 'elevations_end_panels_0', 'elevations_brick_breasts_0',
    'elevations_cornice_brackets_0', 'roof_brick', 'roof_wood', 'roof_glass',
)


def digest(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def main():
    assert digest(BASELINE) == BASE_HASH
    geometry = read(RELEASE / 'Rebuilt/geometry/manifest.json')
    source = next(row for row in geometry['features'] if row['id'] == 'w24024509')
    assert source['owner'] == 'r03_c05'
    origin = geometry['assembled_origin_east_up_south_m']
    scale = geometry['meters_per_stud']
    scan = np.load(SCAN)
    rows = {}
    with open_mapping(BASELINE) as place:
        metadata = field(place, 'manifest')[2]
        assert scale == metadata['metersPerStud'] == .28
        index = {row['node']: row for row in metadata['meshes']}
        for suffix in SUFFIXES:
            row = index[PREFIX + suffix]
            key = row['key']
            blob = virtual_blobs(ET.fromstring(
                b'<root>' + group_bytes(place, 'Geometry', key) + b'</root>'
            ))[key]
            xyz = (geometry_columns(row, blob)[0].astype(float) + row['center']) * scale + origin
            relative = xyz[..., [0, 2]] - scan['o']
            north = relative @ scan['axis']
            east = relative @ scan['normal']
            end = north.min(1) > 20.5
            bounds = None
            if end.any():
                coordinates = np.stack((north[end], east[end], xyz[end, :, 1]), axis=-1)
                bounds = np.round([coordinates.min((0, 1)), coordinates.max((0, 1))], 3).tolist()
            rows[suffix] = dict(key=key, north_end_faces=int(end.sum()),
                                bounds_north_east_up_m=bounds)
    north, east = scan['ab'].T
    y = scan['y']
    lobes = []
    for center in (-3, 0, 3, 5.8):
        select = (north > 21.5) & (north < 23.2) & (abs(east - center) < 0.85)
        select &= y > 110.50
        lobes.append(dict(east_search_center_m=center, points=int(select.sum()),
                          highest_navd88_m=round(float(y[select].max()), 3)))
    receipt = dict(
        status='hold',
        feature_id='w24024509',
        baseline=str(BASELINE.resolve()),
        base_sha256=BASE_HASH,
        merge_spec=None,
        scan_sha256=digest(SCAN),
        archive_thumbnail_sha256=digest(ARCHIVE),
        origin_east_up_south_m=origin,
        meters_per_stud=scale,
        native_readback=rows,
        north_roof_scan_lobes=lobes,
        reason=('The archive confirms a four-part roof silhouette and the existing north façade '
                'rhythm. The four surveyed high spots coincide in height and approximate station '
                'with the existing dormers. They do not independently resolve separate stack '
                'geometry. The references identify botanical relief on framed panels, but do not '
                'resolve the actual motif, order or relief profile on this end.'),
    )
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
