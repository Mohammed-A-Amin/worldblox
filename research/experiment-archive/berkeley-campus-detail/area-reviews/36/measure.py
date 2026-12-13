"""Export hand-picked frontage landmarks with an estimated Valley elevation."""
import hashlib

import numpy as np
from PIL import Image, ImageDraw

from native_sections import depth_at
from probe import EDGES, HERE, edge_coordinates, native_meshes, valley_strip
from worldblox.grid import Grid

VALLEY = 'r94099-e0019'
WEST = 'r94099-e0020'
WHEELER = 'w1410826203-e0007'


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def valley_landmarks():
    groups = {
        'upper_window': [(136, 355, 194, 425), (279, 355, 336, 425),
                         (421, 356, 479, 425), (562, 356, 620, 425),
                         (845, 355, 903, 425), (987, 356, 1045, 425),
                         (1128, 356, 1186, 425), (1270, 355, 1328, 425),
                         (1412, 355, 1469, 425)],
        'upper_louver': [(703, 355, 761, 425)],
        'tall_window': [(132, 522, 215, 865), (273, 522, 356, 865),
                        (413, 522, 498, 865), (969, 522, 1053, 865),
                        (1110, 522, 1194, 865), (1251, 522, 1336, 865),
                        (1392, 522, 1475, 865)],
        'entry_grille': [(551, 519, 633, 791), (690, 519, 774, 791), (830, 520, 914, 791)],
        'entrance_joinery_visible': [(550, 828, 634, 937), (690, 829, 775, 937),
                                     (830, 828, 914, 937)],
        'canopy_fascia': [(539, 793, 632, 824), (685, 793, 780, 824), (830, 793, 925, 824)],
    }
    marks = {f'{key}_{i}': rect(*box) for key, boxes in groups.items()
             for i, box in enumerate(boxes, 1)}
    return marks | {
        'outer_canopy_centers_fit': [(585, 793), (877, 793)],
        'central_canopy_center_holdout': [(732, 793)],
        'landing_at_middle_threshold_fit': [(732, 938)],
        'parapet_base_ledge_fit_proxy': [(380, 270), (1080, 270)],
        'dentil_cornice_upper_edge_holdout_proxy': [(380, 440), (1080, 440)],
        'frieze_panel': rect(453, 459, 1014, 507),
        'pilaster_capital_sample': rect(914, 506, 971, 535),
        'pilaster_fluting_sample': rect(925, 535, 961, 791),
        'spandrel_medallion_sample': rect(998, 870, 1034, 908),
        'spandrel_band': [(990, 919), (1445, 920)],
    }


def wheeler_landmarks():
    return {
        'east_wing_arch_inner': [(1097, 741), (1096, 624), (1096, 611), (1100, 600),
                                 (1107, 592), (1115, 591), (1124, 599), (1130, 610),
                                 (1134, 623), (1135, 747)],
        'east_wing_projecting_balcony': [(1066, 744), (1171, 758), (1171, 767),
                                          (1067, 753)],
        'central_east_upper_sash_1': [(934, 546), (950, 552), (950, 618), (935, 615)],
        'central_east_upper_sash_2': [(998, 564), (1013, 570), (1013, 633), (999, 630)],
        'central_east_lower_sash_1': [(934, 645), (950, 649), (950, 710), (935, 708)],
        'central_east_lower_sash_2': [(999, 661), (1013, 665), (1013, 725), (1000, 723)],
        'central_east_column_1': [(916, 544), (933, 549), (935, 725), (915, 723)],
        'central_east_column_2': [(978, 561), (996, 567), (999, 735), (979, 733)],
        'attic_sash_supporting_context_1': [(928, 445), (949, 453), (950, 473), (929, 467)],
        'attic_sash_supporting_context_2': [(993, 471), (1010, 477), (1010, 490), (993, 486)],
        'central_cornice_lower_edge': [(868, 491), (1035, 543)],
        'existing_south_entry_arches_context': [(741, 741), (823, 749), (900, 757),
                                                   (972, 765), (1034, 773)],
    }


def samples(points, bounds):
    selected = points[np.logical_and.reduce([
        (points[:, i] >= low) & (points[:, i] <= high)
        for i, (low, high) in enumerate(bounds)
    ])]
    assert len(selected) >= 10
    return {'returns': len(selected), 'median_station_elevation_outward_m':
            np.median(selected, axis=0).tolist()}


def register():
    # Stations run west, opposite to horizontal image coordinates.
    controls = {
        'west_canopy': ((56, 59.5), (78.8, 79.8), (-1.45, .9)),
        'center_canopy': ((51, 55.3), (78.8, 79.8), (-1.45, .9)),
        'east_canopy': ((47, 50.8), (78.8, 79.8), (-1.45, .9)),
        'landing': ((51, 55), (74.7, 75.2), (0, 1.5)),
        'parapet_ledge_proxy': ((38, 68), (95.65, 96.05), (-3, -1)),
        'dentil_cornice_proxy': ((38, 68), (90.22, 90.65), (-3, -1)),
    }
    primary, held = [{name: samples(valley_strip_data, bounds) for name, bounds in controls.items()}
                     for valley_strip_data in map(valley_strip, (0, 1))]
    centers = 'median_station_elevation_outward_m'
    station = np.polyfit([585, 877], [primary[k][centers][0] for k in ('west_canopy', 'east_canopy')], 1)
    elevation = np.polyfit([938, 270], [primary[k][centers][1] for k in ('landing', 'parapet_ledge_proxy')], 1)
    checks = [
        ('center_canopy_station', 0, np.polyval(station, 732), 'center_canopy'),
        ('west_canopy_station', 0, np.polyval(station, 585), 'west_canopy'),
        ('east_canopy_station', 0, np.polyval(station, 877), 'east_canopy'),
        ('center_canopy_top', 1, np.polyval(elevation, 793), 'center_canopy'),
        ('dentil_cornice_proxy', 1, np.polyval(elevation, 440), 'dentil_cornice_proxy'),
        ('landing', 1, np.polyval(elevation, 938), 'landing'),
        ('parapet_ledge_proxy', 1, np.polyval(elevation, 270), 'parapet_ledge_proxy'),
    ]
    residuals = {}
    for label, dim, predicted, control in checks:
        observed = held[control][centers][dim]
        residuals[label] = {'predicted_m': float(predicted), 'held_m': observed,
                            'predicted_minus_held_m': float(predicted - observed)}
    assert -.04 < station[0] < -.02 and -.04 < elevation[0] < -.02
    assert abs(residuals['center_canopy_station']['predicted_minus_held_m']) < .5
    return station, elevation, {'control_boxes_station_elevation_outward_m': controls,
                                'primary_control_returns': primary, 'held_control_returns': held,
                                'held_discrepancies': residuals,
                                'primary_unused_center_canopy_station_residual_m':
                                float(np.polyval(station, 732) - primary['center_canopy'][centers][0]),
                                'max_absolute_held_discrepancy_m':
                                max(abs(item['predicted_minus_held_m']) for item in residuals.values())}


def export_photo(name, expected_size, marks, calibration=None):
    file = HERE / f'{name}.jpg'
    with Image.open(file) as original:
        assert original.size == expected_size
        width, height = original.size
        working_height = round(height * 1500 / width)
        labeled = original.resize((1500, working_height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(labeled)
    features = []
    for index, (label, points) in enumerate(marks.items(), 1):
        assert all(0 <= x < 1500 and 0 <= y < working_height for x, y in points)
        pixels = [[round((x + .5) * width / 1500 - .5, 2),
                   round((y + .5) * height / working_height - .5, 2)] for x, y in points]
        feature = {'overlay_label': index, 'name': label, 'source_pixels': pixels}
        if calibration:
            s, z = calibration
            profile = [[round(float(np.polyval(s, x)), 3), round(float(np.polyval(z, y)), 3)]
                       for x, y in points]
            feature['profile_station_elevation_m_in_e0019_extended_frame'] = profile
            ranges = [p[0] for p in profile]
            limit = EDGES[VALLEY]['length_m']
            feature['edge_span'] = ([VALLEY] if max(ranges) <= limit else
                                    [WEST] if min(ranges) >= limit else [VALLEY, WEST])
        features.append(feature)
        color = '#ffcc42' if '_fit' in label or 'holdout' in label else '#6bf4ff'
        if len(points) > 1:
            draw.line([*points, points[0]], fill=color, width=2)
        x, y = points[0]
        for px, py in points:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
        draw.text((x + 4, y - 12), str(index), fill=color, stroke_width=1, stroke_fill='black')
    credit = ('Daniel L. Lu / Wikimedia Commons / CC BY-SA 4.0'
              if calibration else 'Bob Collowan / Wikimedia Commons / CC BY-SA 3.0')
    draw.rectangle((0, working_height-19, 540, working_height), fill='black')
    draw.text((6, working_height-16), f'{credit} | resized and annotated', fill='white')
    overlay = f'{name}-landmarks.png'
    labeled.save(HERE / overlay)
    return {'file': file.name, 'overlay': overlay, 'dimensions_px': expected_size,
            'working_dimensions_px': [1500, working_height], 'sha1': hashlib.sha1(file.read_bytes()).hexdigest(),
            'working_pick_precision_px': 'Approximate manual picks at 1500 px width. Fractional source pixels encode rescaling only.',
            'source_pixel_convention': 'zero-based pixel centres, x right and y down; picked at 1500 px wide then mapped to source',
            'marks': features}


def main():
    import json

    s, z, control = register()
    camera = Grid().project(-122.261896, 37.870893)
    camera_offset = np.array(camera) - EDGES[VALLEY]['start']
    assert camera_offset @ EDGES[VALLEY]['outward'] > 30
    assert all(camera_offset @ EDGES[edge]['outward'] < 0 for edge in ('r94099-e0003', 'r94099-e0004'))
    valley = export_photo('valley-lu', (6066, 4812), valley_landmarks(), (s, z))
    wheeler = export_photo('wheeler-collowan', (3505, 2360), wheeler_landmarks())
    vall_page = 'https://commons.wikimedia.org/wiki/File:Exterior_of_the_Valley_Life_Sciences_Building_dllu.jpg'
    whe_page = 'https://commons.wikimedia.org/wiki/File:Wheeler_Hall,_University_of_California,_Berkeley.jpg'
    valley.update(author='Daniel L. Lu (Dllu)', capture_date='2017-07-01T21:52:02Z', source=vall_page,
                  license='https://creativecommons.org/licenses/by-sa/4.0/',
                  orientation='South central frontage, looking toward the wall from the south; screen right is campus east.')
    wheeler.update(author='Bob Collowan', capture_date='2011-08-20T12:54:09', source=whe_page,
                   license='https://creativecommons.org/licenses/by-sa/3.0/',
                   orientation='South frontage, looking from the southwest; east end and Campanile are at image right.')
    meshes = native_meshes()
    shell_name = 'r03_c02_r94099_0_0_0_building-wall-finish'
    shell = edge_coordinates(meshes[shell_name], EDGES[VALLEY])
    attached = []
    for mark in valley['marks']:
        if not mark['name'].startswith(('tall_window_', 'upper_window_', 'entrance_joinery_visible_')):
            continue
        center = np.mean(mark['profile_station_elevation_m_in_e0019_extended_frame'], axis=0)
        hits = depth_at(shell, *center)
        closest = float(hits.max()) if hits.size else None
        attached.append({'name': mark['name'], 'station_elevation_m': center.tolist(),
                         'nearest_packed_wall_depth_m': closest,
                         'near_edge_envelope': closest is not None and abs(closest) <= .35})
    assert any(item['near_edge_envelope'] for item in attached)
    assert any(not item['near_edge_envelope'] for item in attached)
    review = {
        'packet': 36,
        'status': 'traced both frontages; Valley station/elevation registered as a survey-tied candidate; no installable mesh',
        'photos': {'valley': valley, 'wheeler': wheeler},
        'source_context': {
            'Wheeler': ['https://www.berkeley.edu/map/wheeler-hall/',
                        'https://dac.berkeley.edu/wayfinding/campus-buildings/wheeler-hall',
                        'https://capitalstrategies.berkeley.edu/wheeler-hall-auditorium',
                        'https://news.berkeley.edu/2017/08/23/modernized-wheeler-hall-reopens-at-age-100/'],
            'Valley': ['https://www.berkeley.edu/map/valley-life-sciences-building/',
                       'https://odac.berkeley.edu/node/2050',
                       'https://bds.berkeley.edu/vlsb/history',
                       'https://www.ratcliffarch.com/projects/uc-berkeley-valley-life-sciences-building'],
        },
        'edges': {edge: EDGES[edge] for edge in (VALLEY, WEST, WHEELER)},
        'valley_registration': control | {
            'camera_lonlat': [-122.261896, 37.870893],
            'camera_east_south_m': list(camera),
            'camera_offset_outward_of_e0019_m': float(camera_offset @ EDGES[VALLEY]['outward']),
            'conflicting_prior': 'research/transfer/front-photo/valley.json uses the same SHA-1 and assigns the north face. The Commons camera point is outside the south edge and behind the north edges. The south survey shows the three photographed canopies.',
            'fit': 'Independent affine station and elevation versus 1500 px working frame. Outer canopy positions fix horizontal scale and translation. Landing top and likely parapet-base ledge fix vertical scale and translation. Ledge correspondence and flat image assumptions are approximate.',
            'station_slope_intercept': s.tolist(), 'elevation_slope_intercept': z.tolist(),
            'station_west_of_seam': 'Extended e0019 coordinate used for reported profiles; beyond 55.001 m reproject onto e0020 before any 3D fit.',
            'survey_inputs': ['build/facade-strips/valley-wide-0-{3,4}.npz',
                              'build/facade-strips/valley-wide-1-{3,4}.npz'],
            'validation_scope': 'Older-flight returns held from the fit. Selection boxes were manually identified. Residuals measure canopy, landing, and ledge proxies, without independently validating window corners or depths.',
        },
        'wheeler_measurement': {
            'visible': 'Eastern arched upper wing window, balcony, adjoining sashes, columns, attic and cornice. Older photograph predates the 2017–18 renewal. Berkeley News reports that historic windows were repaired.',
            'occlusion': 'Trees obscure western bays and part of the central section. The existing entrance arches are marked only as orientation context.',
            'metric_controls': 'Packed shell is close to the mapped edge plane. Adjacent procedural windows and arches do not provide independent photo-to-metre correspondence. Perspective and mixed relief defeat an uncalibrated scale assignment.',
            'held_discrepancies': None,
        },
        'mesh_decision': {
            'state': 'withheld',
            'blocked_by': 'Valley shell ray intersections at exterior window heights either meet the OSM envelope or fall through to interior/rear geometry at several stations. Survey ledges are inboard of the mapped envelope and sample distinct protrusions, leaving the apertures’ backing plane and opening recess unresolved. Wheeler only has pixel-space registration.',
            'landmark_center_native_wall_rays': attached,
            'readback': 'native-sections.log and native-readback.log sample the refined packed place; source building meshes are untouched.',
            'interior_and_materials': 'Reference imagery only. No shell cuts, exposed interior, or decals.',
        },
        'verification': {
            'commands_from_repository_root': [
                'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python build/berkeley-campus-detail/area-reviews/36/probe.py',
                'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python build/berkeley-campus-detail/area-reviews/36/native_sections.py',
                'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python build/berkeley-campus-detail/area-reviews/36/measure.py',
            ],
            'scope': 'Local photo marks, survey control and holdout estimates, and native mesh readback. Full build and Studio were outside packet scope.',
        },
        'scores': {'fidelity_score': None, 'reason': 'The checks compare geometric landmarks and shell intersections.'},
    }
    (HERE / 'review.json').write_text(json.dumps(review, indent=2) + '\n')


if __name__ == '__main__':
    main()
