"""Check whether the photo-supported slab would be visible at its measured depth."""
from fit import wall_faces
from probe import EXPECTED, OUT, PLACE, field, open_mapping

import json

import numpy as np
from shapely import union_all
from shapely.geometry import Polygon, box

HOST = 'r00_c04_w24025437_0_0_0_building'
slab_screen = box(10, 101.56, 21, 101.67)
with open_mapping(PLACE) as mapping:
    meshes = field(mapping, 'manifest')[2]['meshes']
    intersections = {}
    for node in (HOST + '-wall-finish', 'Collision-' + HOST):
        faces = wall_faces(mapping, next(row for row in meshes if row['node'] == node))
        frontal = faces[np.max(abs(faces[:, :, 2]), axis=1) < .001]
        polys = [poly for face in frontal if (poly := Polygon(face[:, :2])).area > 0]
        intersections[node] = float(union_all(polys).intersection(slab_screen).area / slab_screen.area)

flights = {}
for name in ('CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'):
    points = np.load(OUT / f'{name}.npy')
    s, d, z = points[:, :3].T
    band = (s >= 7) & (s <= 24) & (d >= -2.5) & (d <= 0) & (abs(z - 101.62) <= .10)
    samples = points[band, :3]
    flights[name] = {
        'screened_returns': len(samples),
        'median_up_m': float(np.median(samples[:, 2])),
        'station_min_max_m': [float(samples[:, 0].min()), float(samples[:, 0].max())],
        'northernmost_support_from_osm_edge_m': float(samples[:, 1].max()),
    }

assert all(fraction > .99 for fraction in intersections.values()), intersections
sources = [
    'https://www.google.com/maps/@?api=1&map_action=pano&pano=YDC5pKV5RSKCs7n7poDqnA&heading=180&pitch=0&fov=90',
    'https://www.google.com/maps/@?api=1&map_action=pano&pano=TgFToqGcAkrbKfdJBSESHw&heading=146&pitch=2&fov=90',
    'https://www.google.com/maps/@?api=1&map_action=pano&pano=6JlrxyUFCLy3dIod3QI8qQ&heading=196&pitch=4&fov=90',
    'https://www.openstreetmap.org/way/24025437',
]
receipt = {
    'status': 'hold',
    'feature_id': 'w24025437',
    'scope': 'McCone Hall north façade',
    'baseline': str(PLACE),
    'base_sha256': EXPECTED,
    'merge_spec': None,
    'observed_feature': 'Projecting concrete slab over north lower windows, visible in March 2025 Soule Road panoramas.',
    'sources': sources,
    'survey_plane_screen': flights,
    'v21_occluded_fraction_of_slab_top_band': intersections,
    'hold_reason': ('The supported slab top lies behind the flat V21 visual and collision planes. '
                    'Trees obscure enough of the real recessed wall and balcony junction to prevent a bounded wall cut. '
                    'Moving the slab in front of the inaccurate V21 wall would lose survey registration.'),
    'native_readback': 'v21-readback.json',
}
(OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
