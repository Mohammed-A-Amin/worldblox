"""Trace visible segments in source pixels and produce a review contact sheet."""
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
cache = HERE.parents[1] / 'accessibility-photos'
raw = json.loads((cache/'receipt.json').read_text())
receipt = raw if isinstance(raw, list) else next(
    value for value in raw.values() if isinstance(value, list)
    and any(isinstance(row, dict) and 'replay_image_sha256' in row for row in value))
traces = {
    '719d0d467b139342e3.jpg': {
        'same_left_door_outer_right_jamb': [(228,43),(231,559)],
        'same_left_door_transom_rail_visible_part': [(0,241),(208,264)],
        'same_left_door_pair_seam_visible_part': [(93,264),(93,555)],
        'same_near_upper_window_right_jamb_and_sill': [(481,0),(504,226),(401,207)],
        'upper_band_visible_sill_segments': [
            [(609,84),(655,113)],[(713,135),(754,153)],[(771,157),(805,172)],
            [(818,174),(848,185)],[(855,186),(880,198)],[(888,200),(905,209)],
            [(917,210),(929,220)]],
        'lower_band_visible_head_segments': [
            [(617,191),(660,208)],[(717,221),(748,228)],[(768,235),(791,241)],
            [(805,247),(826,252)],[(835,256),(852,259)],[(861,265),(876,269)],
            [(882,274),(897,278)],[(920,283),(934,288)]],
    },
    'add216c5dd3da6a3cc.jpg': {
        'left_door_outer_jambs_and_threshold': [[(386,0),(393,513)],[(616,12),(624,498)],[(424,528),(617,501)]],
        'left_door_frame_visible_top_and_jambs': [(415,3),(583,23),(606,498)],
        'left_door_transom_rail': [(419,183),(598,203)],
        'left_door_pair_seam': [(510,201),(524,515)],
        'left_door_midrails': [[(427,383),(506,378)],[(533,378),(595,374)]],
        'left_door_pull_centres': [(512,382),(530,379)],
        'same_near_upper_window_right_jamb_and_sill': [(854,0),(881,145),(785,132)],
        'same_near_lower_window_visible_head_and_right_jamb': [(1027,98),(1069,109),(1076,307)],
        'plaque_near_left_door': [(675,289),(691,280),(710,293),(712,349),(676,355),(675,289)],
    },
    '19232da0683f71e2f6.jpg': {
        'right_door_outer_jambs_visible_part': [[(332,0),(330,559)],[(786,0),(794,559)]],
        'right_door_transom_rail': [(345,41),(767,39)],
        'right_door_pair_seam': [(550,57),(550,558)],
        'right_door_midrails': [[(371,399),(527,399)],[(585,396),(743,396)]],
        'right_door_pull_centres': [(539,400),(570,397)],
    },
}
panels = []
ledger = []
for filename, annotations in traces.items():
    source = next(row for row in receipt if row.get('file') == filename)
    path = cache/filename
    digest = sha256(path.read_bytes()).hexdigest()
    assert digest == source['replay_image_sha256']
    with Image.open(path) as original:
        assert list(original.size) == source['size_px']
        capture = original.getexif().get_ifd(34665).get(36867) or original.getexif().get(306)
        panel = original.convert('RGB')
    draw = ImageDraw.Draw(panel)
    for label, values in annotations.items():
        lines = [values] if isinstance(values[0], tuple) else values
        color = '#4ff6ff' if 'window' in label or 'band' in label else '#ffda50'
        for line in lines:
            assert all(0 <= x < panel.width and 0 <= y < panel.height for x, y in line)
            if 'pull_centres' in label:
                for x,y in line:
                    draw.ellipse((x-3,y-3,x+3,y+3), fill=color)
            else:
                draw.line(line, fill=color, width=2)
    panels.append(panel)
    ledger.append(dict(file=str(path.relative_to(HERE.parents[1])),url=source['url'],
                       page=source['matches'][0]['page'],sha256=digest,size_px=source['size_px'],
                       capture_date_exif=capture, annotations_px=annotations))
sheet = Image.new('RGB',(1140,560*len(panels)))
for i,panel in enumerate(panels):
    sheet.paste(panel,(0,560*i))
sheet.save(HERE/'photo-trace.png')
(HERE/'photo-trace.json').write_text(json.dumps(dict(
    coordinates='Original uncropped source pixels from top left, manual visual picks, typically within 2–5 px. Groups of segments preserve occlusions and frame truncation.',sources=ledger),indent=2)+'\n')
