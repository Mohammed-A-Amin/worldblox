"""Draw an orthographic material-class comparison from reopened mesh payloads."""
from PIL import Image, ImageDraw
import numpy as np

from build_frontage import COURTYARD, NODE, PATCH
from probe import BASE, ORIGIN, OUT, SCALE, corners, field, local, open_mapping


def panel(path, label):
    image = Image.new('RGB', (850, 270), '#bbb8b0')
    draw = ImageDraw.Draw(image)
    faces = []
    with open_mapping(path) as place:
        rows = field(place, 'manifest')[2]['meshes']
        for row in (r for r in rows if r['node'] in {COURTYARD, NODE}):
            columns = corners(place, row)
            xyz = local((columns[0] + row['center'])*SCALE + ORIGIN)
            keep = ((xyz[..., 0].max(1) >= 15) & (xyz[..., 0].min(1) <= 28)
                    & (xyz[..., 1].max(1) >= 131.62) & (xyz[..., 1].min(1) <= 136)
                    & (np.abs(xyz[..., 2]) < 1).all(1))
            for index in np.flatnonzero(keep):
                tri = xyz[index]
                if row['node'] == NODE:
                    color = tuple(columns[3][index, 0, :3])
                else:
                    color = '#928b80' if tri[:,2].mean() < -.009 else '#b8afa1'
                faces.append((tri[:,2].mean(), tri, color))
    for _, tri, color in sorted(faces, key=lambda face: face[0]):
        polygon = [(66*(u-15), 48+48*(136-y)) for u,y,_ in tri]
        draw.polygon(polygon, fill=color)
    draw.rectangle((0, 258, 849, 269), fill='#7b796c')
    draw.rectangle((0, 0, 849, 32), fill='#33312e')
    draw.text((13, 11), label, fill='white')
    return image


def main():
    before, after = panel(BASE, 'V21 courtyard wall'), panel(PATCH, 'Packed candidate')
    comparison = Image.new('RGB', (850, 540))
    comparison.paste(before, (0, 0))
    comparison.paste(after, (0, 270))
    comparison.save(OUT/'packed-frontage.png')


if __name__ == '__main__':
    main()
