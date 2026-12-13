from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from worldblox import mapdata, survey
from worldblox.grid import Grid

HERE = Path(__file__).parent
CACHE = Path('.cache/worldblox/survey')
GRID = Grid()
IDS = ('w874446647', 'w874446648', 'w24024500.0')


def footprint_data():
    source = HERE.parents[1]/'complete/Rebuilt/geometry/sources.json'
    hashes = json.loads(source.read_text())['map']['responses_sha256']
    read = mapdata._read

    def read_pinned(url, cache, sources):
        path = cache / (sha256(url.encode()).hexdigest()[:24] + '.json')
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != hashes.get(url):
            raise ValueError(f'Missing or changed pinned map response for {url}')
        return read(url, cache, sources)

    mapdata._read = read_pinned
    try:
        footprints, _, _ = mapdata.load_map(GRID, Path('.cache/osm'), building_passages=True)
    finally:
        mapdata._read = read
    return {k: (s, t) for k, s, t in footprints if k in IDS}


def inputs():
    fingerprint = survey._fingerprint(GRID)
    path = CACHE / 'raw' / 'naip-2022' / fingerprint / 'rgba-nir.tif'
    with Image.open(path) as raw:
        step, tie = raw.tag_v2[33550], raw.tag_v2[33922]
        image = np.array(raw)[..., :3]
    west, north = GRID.project(tie[3], tie[4])
    east, south = GRID.project(tie[3]+step[0]*image.shape[1], tie[4]-step[1]*image.shape[0])
    fixed = CACHE / 'derived' / fingerprint
    scans = []
    for dataset in (survey.PRIMARY, survey.REFERENCE):
        with np.load(fixed / dataset / 'raster.npz') as raster:
            scans.append(raster['surface'])
    return image, (west, east, south, north), scans


def main():
    from fit import OUTLINE

    data = footprint_data()
    image, extent, scans = inputs()
    print(GRID.bounds, survey._fingerprint(GRID))
    xmin, zmin, xmax, zmax = 815, 262, 940, 360
    size = (750, 588)
    west, east, south, north = extent
    col = lambda x: (x-west)*image.shape[1]/(east-west)
    row = lambda z: (z-north)*image.shape[0]/(south-north)
    rgb = Image.fromarray(image).crop((col(xmin),row(zmin),col(xmax),row(zmax)))
    views = [rgb.resize(size, Image.Resampling.NEAREST)]
    for raster in scans:
        h = survey.HALO
        surface = raster[zmin+h:zmax+h, xmin+h:xmax+h]
        value = np.nan_to_num((surface - 110) / 15, nan=0.)
        views.append(Image.fromarray((255*np.clip(value,0,1)).astype('uint8')).convert('RGB').resize(size, Image.Resampling.NEAREST))
    result = Image.new('RGB', (size[0]*3, size[1]))
    for i, view in enumerate(views):
        draw = ImageDraw.Draw(view)
        for k, (shape, tags) in data.items():
            if i == 0:
                print(k,shape.bounds,tags)
            draw.line([((x-xmin)*6,(z-zmin)*6) for x,z in shape.exterior.coords], fill={'w874446648':'yellow','w874446647':'cyan','w24024500.0':'orange'}[k])
        draw.line([((x-xmin)*6,(z-zmin)*6) for x,z in OUTLINE.exterior.coords], fill='#ff72bf', width=2)
        for x in range(xmin,xmax,5):
            draw.text(((x-xmin)*6,1),str(x),fill='white')
        for z in range(zmin,zmax,5):
            draw.text((0,(z-zmin)*6),str(z),fill='white')
        result.paste(view,(size[0]*i,0))
    result.save(HERE/'source-comparison.png')


if __name__ == '__main__':
    main()
