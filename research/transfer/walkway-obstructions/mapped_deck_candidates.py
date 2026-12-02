"""Find mapped upper-level outdoor paths that cross building parts in an export."""
import json
from pathlib import Path
import sys

from shapely.strtree import STRtree

from worldblox.grid import Grid
from worldblox.mapdata import load_map


def candidates(package):
    manifest=json.loads((package/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen'])
    buildings,scene,snapshot=load_map(grid,Path('.cache/osm'),building_passages=True)
    expected=json.loads((package/'sources.json').read_bytes())['map']['responses_sha256']
    if snapshot['responses_sha256']!=expected:
        raise ValueError('Map snapshot differs from the evaluated campus')
    tree=STRtree([p for _,p,_ in buildings])
    hits=[]
    for path in scene.features:
        if path.centerline is None or path.tags.get('highway') not in {'footway','pedestrian','path'}:
            continue
        if path.tags.get('indoor')!='no' or path.tags.get('covered','no')!='no':
            continue
        try:
            level=float(path.tags.get('level',''))
        except ValueError:
            continue
        if level<=0:continue
        for i in tree.query(path.centerline,predicate='intersects'):
            fid,part,tags=buildings[i]
            inside=part.buffer(-.10).intersection(path.centerline).length
            if inside<2:continue
            hits.append(dict(way=path.id,building=fid,name=tags.get('name'),level=level,length_inside_m=round(inside,2)))
    return hits


if __name__=='__main__':
    print(json.dumps(candidates(Path(sys.argv[1])),indent=2))
