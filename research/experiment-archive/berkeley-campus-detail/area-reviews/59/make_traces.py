"""Consolidate original-pixel trace controls and reference receipts."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
detail = here.parents[1]
receipt = json.loads((detail / 'accessibility-photos/receipt.json').read_text())
wide = {
    'W1 opening': [[36,56],[161,57],[145,214],[28,212]],
    'W2 opening': [[243,58],[368,59],[361,216],[240,214]],
    'W3 opening': [[451,59],[572,59],[573,217],[453,216]],
    'W4 opening': [[652,60],[775,60],[785,218],[656,217]],
    'W5 opening': [[855,61],[977,61],[990,221],[868,219]],
    'visible canopy soffit': [[0,318],[786,322],[781,379],[0,378]],
    'right jamb return': [[786,322],[788,553],[775,543],[781,379]],
    'column': [[383,326],[397,322],[414,325],[424,338],[418,552],[411,559],[377,559],[372,552],[379,344]],
    'door pair': [[199,400],[324,401],[327,537],[192,539]],
}
close = {
    'left leaf': [[355,0],[500,0],[507,357],[365,354]],
    'right leaf': [[518,0],[676,0],[684,364],[522,357]],
    'left sidelight': [[210,0],[348,0],[355,350],[219,343]],
    'right sidelight': [[684,0],[887,0],[883,372],[688,363]],
    'actuator': [[1029,205],[1132,205],[1139,559],[998,559],[1000,253],[1027,253]],
}
out = []
for photo in receipt['photos']:
    if photo.get('file') not in ('892e1ad5d4ea66dec9.jpg', '0375e1bd34b437170f.jpg'):
        continue
    is_wide = photo['file'].startswith('892')
    out.append(dict(url=photo['url'], source_page=photo['matches'][0]['page'],
                    cached_file='accessibility-photos/'+photo['file'],
                    sha256=photo['replay_image_sha256'], size_px=photo['size_px'],
                    annotation='wide-trace.png' if is_wide else 'close-trace.png',
                    traces=wide if is_wide else close,
                    notes=('Approximate outlines in original pixels. Door opening is on the recessed plane. The canopy is cropped at left.'
                           if is_wide else 'Approximate outlines in original pixels. The upper door frame and actuator base are cropped.')))
out.append(dict(url='https://www.berkeley.edu/wp-content/uploads/2024/04/koshland.jpg',
                cached_file='photo-reference/5c9e2b9ca87be9e8.jpg',
                sha256='ad1b77fc38f3867b94885532a13e721ffa4ff773811454deb875017a3db96120',
                size_px=[257,170], annotation='oblique-trace.png',
                notes='The upload path dates to April 2024. Capture date is unknown. The entrance is visible at low resolution.',
                traces={'recess':[[126,125],[196,137],[197,161],[127,162]],
                        'near corner':[[66,0],[68,0],[68,166],[65,166]]}))
assert len(out) == 3
(here / 'photo-traces.json').write_text(json.dumps(out, indent=2)+'\n')
