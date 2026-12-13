from probe import *
m = read(BASE/'Rebuilt/geometry/manifest.json')
g = Grid(m['bounds_wsen'])
s = load_map(g,Path('.cache/osm'),building_passages=True)[1]
for way in WAYS:
    f = next(f for f in s.features if f.id == way)
    print(way,flush=True)
    for a in s.features:
        if a.id != way and a.kind in ('road','steps','bridge') and (overlap:=a.geometry.intersection(f.geometry)).area > .005:
            print(a.id, a.kind, a.tags, round(overlap.area,3), overlap.bounds, a.centerline.wkt,flush=True)
