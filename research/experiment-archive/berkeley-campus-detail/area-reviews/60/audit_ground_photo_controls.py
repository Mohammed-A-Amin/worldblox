"""Record ground-photo and historical drawing evidence for a proposed Gilman east edit."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PHOTO_PAGE = 'https://odac.berkeley.edu/wayfinding/campus-buildings/gilman-hall'
PHOTO_DIR = 'https://odac.berkeley.edu/sites/default/files/buildings-1_0/buildings-1/'
AIRBORNE = {
    'CA_AlamedaCo_3_2021': 'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json',
    'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018': 'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json',
}


def values(array):
    return {'points': len(array), 'elevation_navd88_m': np.round(np.percentile(array, [10, 50, 90]), 3).tolist() if len(array) else None}


def record():
    photos = {}
    for name in ('Building', 'Entrance-Left', 'Entrance-Right'):
        image_path = HERE / f'gilman-original-{name}.jpg'
        with Image.open(image_path) as image:
            exif = image.getexif()
            gps = exif.get_ifd(34853)
            assert exif.get(272) == 'iPhone 7'
            assert image.size in ((800, 600), (600, 800))
            photos[name] = {
                'url': PHOTO_DIR + f'Gilman-{name}.jpg',
                'size_px': image.size,
                'sha256': hashlib.sha256(image_path.read_bytes()).hexdigest(),
                'gps_timestamp_date': gps[29],
                'edit_timestamp': exif[306],
                'gps_reported_horizontal_error_m': float(gps[31]),
                'image_direction_true_deg': float(gps[17]),
            }
    surveys = {}
    for dataset, url in AIRBORNE.items():
        with np.load(HERE / f'{dataset}-gilman-east.npz') as arr:
            station, across, elevation = (arr[name] for name in ('along', 'across', 'elev'))
        window = (across >= .35) & (across <= 1.1) & (elevation >= 106.6) & (elevation <= 106.95)
        surveys[dataset] = {
            'source': url,
            'north_planter_gap': values(elevation[window & (station >= 12) & (station <= 13.9)]),
            'south_planter_gap': values(elevation[window & (station >= 43.4) & (station <= 45.6)]),
        }
    fits = json.loads((HERE/'south-door-calibration.json').read_text())
    near = fits['Entrance-Left']['outer_face_station_then_elevs_m']
    wide = fits['Building']['outer_face_station_then_elevs_m']
    scan = HERE/'randall-leaf-645.jpg'
    source = {
        'feature': 'w24025037',
        'decision': 'Hold exact entrance geometry pending independent measured jamb stations or a more distributed control photo.',
        'historical_source': {
            'page_scan': 'https://archive.org/download/iecindustrialeng10amer/page/n645/mode/1up',
            'published': 'August 1918, Merle Randall, 10(8), 634–640, Figure 1',
            'doi': 'https://doi.org/10.1021/ie50104a035',
            'sha256': hashlib.sha256(scan.read_bytes()).hexdigest(),
            'matching_conclusion': 'The first-floor east plan shows a single exterior stair. Modern ground photographs show two doors at the plane of an elevated courtyard, so the plan does not establish either current jamb.',
        },
        'photo_page': PHOTO_PAGE,
        'uncropped_photos': photos,
        'survey': surveys,
        'metrics': {
            'close_photo_control_rmse_px': fits['Entrance-Left']['fit_rmse'],
            'overview_photo_control_rmse_px': fits['Building']['fit_rmse'],
            'common_jamb_station_disagreement_m': abs(near[1] - wide[1]),
            'common_jamb_threshold_disagreement_m': abs(near[-1] - wide[-1]),
            'close_photo_worst_control_held_out_px': max(c['error_px'] for c in fits['Entrance-Left']['leave_one_control_out_m']),
            'overview_photo_worst_control_held_out_px': max(c['error_px'] for c in fits['Building']['leave_one_control_out_m']),
        },
    }
    assert source['metrics']['common_jamb_station_disagreement_m'] > .25
    assert source['metrics']['common_jamb_threshold_disagreement_m'] > .20
    assert surveys['CA_AlamedaCo_3_2021']['south_planter_gap']['points'] > 25
    (HERE / 'historical-and-survey-controls.json').write_text(json.dumps(source, indent=2) + '\n')
    print(json.dumps({'decision': source['decision'], **source['metrics'], 'survey': surveys}, indent=2))


if __name__ == '__main__':
    record()
