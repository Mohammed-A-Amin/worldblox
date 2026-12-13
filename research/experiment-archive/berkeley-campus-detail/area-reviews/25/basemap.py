"""Decode UC Berkeley's public vector basemap over the frozen grid."""
import gzip
import hashlib
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

from mapbox_vector_tile import decode
from pyproj import Transformer
from shapely import make_valid, transform, union_all
from shapely.geometry import Point, shape

BASEMAP = ('https://vectortileservices8.arcgis.com/xO7xc7eouQslhc8a/arcgis/rest/services/'
           'UC_Berkeley_basemap_with_buildings/VectorTileServer')


def basemap_polygons(grid, cache):
    project = Transformer.from_crs(3857, 4326, always_xy=True)
    half_world = 20037508.342789244
    zoom = 17
    tile_size = 2 * half_world / 2 ** zoom

    def tile_xy(lon, lat):
        x = (180 + lon) / 360 * 2 ** zoom
        y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2 ** zoom
        return int(x), int(y)

    w, s, e, n = grid.bounds
    left, top = tile_xy(w, n)
    right, bottom = tile_xy(e, s)
    addresses = [(x, y) for y in range(top, bottom + 1) for x in range(left, right + 1)]

    def download(address):
        x, y = address
        url = f'{BASEMAP}/tile/{zoom}/{y}/{x}.pbf'
        path = cache / f'{zoom}-{y}-{x}.pbf'
        if not path.exists():
            path.write_bytes(urlopen(url, timeout=30).read())
        return url, path.read_bytes()

    groups = defaultdict(list)
    receipts = {}
    labels = set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (x, y), (url, data) in zip(addresses, pool.map(download, addresses)):
            receipts[url] = hashlib.sha256(data).hexdigest()
            tile_west = -half_world + x * tile_size
            tile_north = half_world - y * tile_size
            layers = decode(gzip.decompress(data) if data.startswith(bytes([31, 139])) else data)
            for key, layer in layers.items():
                if key not in {'Buildings', 'Buildings LBNL', 'Building_RegionalNonUCB', 'Buildings/label'}:
                    continue
                scale = tile_size / layer['extent']

                def locate(east, north):
                    return grid.project(*project.transform(tile_west + east * scale,
                                                           tile_north - tile_size + north * scale))

                for feat in layer['features']:
                    geom = make_valid(transform(shape(feat['geometry']), locate, interleaved=False))
                    if key == 'Buildings/label':
                        if geom.intersects(grid.polygon):
                            labels.add((feat['properties']['_name'], round(geom.x, 1), round(geom.y, 1)))
                    elif geom.intersects(grid.polygon):
                        groups[key].append(geom.intersection(grid.polygon))
    # Dissolve tile buffer overlaps. Adjacent footprints can form connected complexes.
    polygons = []
    for layer, geometries in sorted(groups.items()):
        dissolved = union_all(geometries)
        for polygon in getattr(dissolved, 'geoms', [dissolved]):
            if polygon.geom_type == 'Polygon' and polygon.area > 1:
                names = sorted({name for name, x, z in labels if polygon.covers(Point(x, z))})
                polygons.append((layer, polygon, names))
    return polygons, receipts
