"""Export original-pixel observations and a gated native wall registration."""
import json
from pathlib import Path

import numpy as np

from inspect_native import inspect
from measure import EDGE, EDGES, P, compare_second_view, solve

ODAC = 'https://odac.berkeley.edu/wayfinding/campus-buildings/'
FILES = 'https://odac.berkeley.edu/sites/default/files/'
DURANT = 'buildings-1_0/buildings-1/'


def source(file, size, page, url, date, credit, marks, visibility):
    return dict(file=file, dimensions_px=size, source_page=page, image_url=url,
                capture_date_as_recorded=date, attribution=credit,
                landmarks_px=marks, visibility=visibility)


def native_anchors():
    vertices = inspect()
    results = {}
    for key, edge in [('mesh_03487', EDGE), ('mesh_03486', EDGE),
                      ('mesh_03396', EDGES['r18934-e0006'])]:
        points = np.asarray(vertices[key])
        delta = points[:, [0, 2]] - edge['start']
        station = delta @ edge['axis']
        on_face = (abs(delta @ edge['outward']) < .025) & (station > -.03) & (
            station < edge['length_m'] + .03)
        levels = points[on_face, 1]
        results[key] = dict(edge=edge['id'], vertices=len(levels),
                            level_span_m=[float(levels.min()), float(levels.max())])
    assert abs(results['mesh_03486']['level_span_m'][1] - 96.92756) < .002
    return results


def main():
    metric, camera = solve()
    check = compare_second_view()
    credit = 'UC Berkeley Office of Disability Access & Compliance; photographer unlisted'
    dwinelle = {
        'left portal': [[370, 436], [413, 435], [414, 519], [370, 520]],
        'center portal': [[448, 435], [490, 435], [491, 519], [448, 520]],
        'right portal': [[526, 435], [568, 434], [568, 518], [525, 519]],
        'left window': [[292, 437], [330, 436], [330, 500], [292, 501]],
        'right window': [[605, 433], [643, 432], [644, 495], [606, 496]],
        'center upper sash': [[452, 265], [486, 265], [487, 312], [452, 312]],
        'center middle sash': [[451, 344], [487, 344], [488, 400], [451, 400]],
        'visible canopy fascia segment': [[351, 406], [584, 404], [584, 413], [351, 415]],
    }
    photos = {
        'durant_commons': source(
            'durant-commons.jpg', [4000, 3000],
            'https://commons.wikimedia.org/wiki/File:Durant_Hall_-_2015-07-25.JPG',
            'https://upload.wikimedia.org/wikipedia/commons/a/a4/Durant_Hall_-_2015-07-25.JPG',
            '2015-07-25 17:12:37', 'James Lin, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)',
            {key: value.astype(int).tolist() for key, value in P.items()},
            'West wall lit; south return shaded; plantings obscure lower south bays.'),
        'durant_odac': source(
            'durant-west-odac.jpg', [800, 600], ODAC+'durant-hall', FILES+DURANT+'Durant-Building.jpg',
            '2018-09-07 13:47:48', credit,
            {**check['control_landmarks_odac_px'], 'west_door': check['observed_door_odac_px']},
            'Lower entry and center bays visible. Lamps cross windows and trim; cornice and right end crop out.'),
        'durant_door': source(
            'durant-west-door-odac.jpg', [800, 600], ODAC+'durant-hall', FILES+DURANT+'Durant-Entrance.jpg',
            '2018-09-07 13:47:46', credit,
            {'outer right jamb at paving': [474, 490], 'outer left jamb at paving': [223, 554],
             'track left visible end': [225, 501], 'track right visible end': [414, 466]},
            'Steel surround, glazing, pull, and threshold visible. Head partly clipped.'),
        'dwinelle': source(
            'dwinelle-odac.jpg', [4032, 3024], ODAC+'dwinelle-hall', FILES+'dwinelle_building.jpg',
            '2018-01-31 11:38:50', credit,
            {key: np.rint(np.array(value) * 4.032).astype(int).tolist()
             for key, value in dwinelle.items()},
            'Central doors, transoms, sash windows, fascia, railing and steps visible; trees obscure wall ends.'),
    }
    report = dict(
        packet='34', status='photo_observations_exported_metric_patch_rejected',
        pixel_convention='Original JPEG raster pixels, origin top left, x right, y down. Manual picks on resized copies scaled back to source. Polygon corners start at image upper left when applicable. Capture timestamps are from JPEG metadata; Commons catalogue independently agrees for the 2015 photo.',
        sources=photos,
        additional_sources={
            'https://www.berkeley.edu/map/dwinelle-hall/': 'Official building identity and split entrance levels.',
            'https://www.berkeley.edu/map/durant-hall/': 'Official building identity.',
            'https://tdps.berkeley.edu/about/directions/15-dwinelle': 'Confirms plaza-side main entrance faces east.',
            'https://www.cavagnero.com/project/uc-berkeley-durant-hall/': 'Renovation confirms glass and steel insertion. The project image is elevated and undated, so it serves as context only.',
        },
        durant=dict(
            wall='West wall and its accessible lower entrance. Shaded Commons return is south.',
            observed='Five middle window bays, five upper bays (three paired), three segmental pediments, cornice and belt, lower door and visible basement window. Close-up corroborates steel surround and threshold.',
            edge=EDGE,
            controls='Vanishing directions from west and south cornice and belt lines, with centered principal point and square pixels assumed. Scale and datum from the 25.472 m shell span and 96.928 m packed eave. The projecting cornice endpoints may differ from the modeled shell corners. The shell base lacks a verified threshold correspondence.',
            provisional_station_elevation_m=metric, camera=camera,
            withheld_cross_view_door=check,
            decision='No mesh. Door residual spans 58.8–83.0 px on the 800 px source. The control fit uses upper and middle window heads, and the holdout extrapolates toward the door. Manual picks, facade depth, and camera assumptions may contribute. Absolute elevation and recess depth remain unverified. No fidelity score assigned.'),
        dwinelle=dict(
            wall='East-facing Dwinelle Plaza main entrance',
            candidate_edge='r18934-e0006', candidate_edge_accepted=False,
            observed='Three tall entrance portals with transoms, flanking windows, upper sashes, canopy fascia and railing, and plaza steps.',
            decision='Pixel observations only. The tree cover and lack of independently matched endpoints prevent accepted metric station or elevation and a meaningful holdout.'),
        native=dict(
            packed_place='build/berkeley-campus-detail/refined/Roblox Studio/Campus/Berkeley Campus - Survey and Facade Detail.rbxlx',
            edge_source='build/wall-observability/edges.json',
            survey_axes='east, up, south in meters', anchors=native_anchors()),
        integration='Exterior evidence only. Shell untouched. No mesh, interior geometry or photo decals.',
    )
    Path(__file__).with_name('review.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
