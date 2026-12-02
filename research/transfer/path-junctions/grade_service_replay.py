"""Compare same-input full exports at removed footway polygons and their margins."""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np
import shapely
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _footway_service_surface


def sites(grid):
    _, scenery, _ = load_map(grid, Path('.cache/osm'))
    probes = defaultdict(list)
    for f in scenery.features:
        if f.tags.get('highway') != 'footway':
            continue
        original = f.geometry.intersection(grid.polygon)
        removed = original.difference(_footway_service_surface(f, scenery, original))
        for area in shapely.get_parts(removed):
            if area.area <= 1e-6:
                continue
            margin = area.buffer(.25)
            west, north, east, south = margin.bounds
            gx, gz = np.meshgrid(np.arange(west,east,.08),np.arange(north,south,.08))
            xy = np.c_[gx.ravel(),gz.ravel()]
            # Guarantee an interior probe even when a narrow sliver misses the lattice.
            xy = np.vstack((area.representative_point().coords, xy[shapely.intersects_xy(margin,*xy.T)]))
            for tile in grid.tiles():
                sel = shapely.intersects_xy(tile.polygon,*xy.T)
                if sel.any():
                    probes[tile.key].append((f.id, xy[sel]))
    return probes


def paved_heights(scene, offset, xy):
    layers = []
    materials = set()
    for n in scene.graph.nodes_geometry:
        match = re.search(r'_(asphalt|concrete|pavers|stone|brick|gravel|wood)_(\d+)$', n)
        if match:
            mat = match[1]
            if mat in materials:
                continue
            materials.add(mat)
            nodes = [k for k in scene.graph.nodes_geometry if re.search('_'+mat+r'_\d+$',k)]
            layers.append(mesh_heights(_world_mesh(scene,nodes,offset),xy))
    z = np.array(layers)
    return np.fmax.reduce(z), np.isfinite(z).sum(axis=0)


def run(base, out, report):
    manifests = [json.loads((p/'manifest.json').read_text()) for p in (base,out)]
    m = manifests[0]
    grid = Grid(m['bounds_wsen'],m['tile_size_m'])
    points = sites(grid)
    changes, rows = [], []
    for a,b in zip(m['tiles'],manifests[1]['tiles'],strict=True):
        assert a['id']==b['id']
        key = a['id']
        if a['sha256']!=b['sha256']:
            changes.append(key)
        if key not in points:
            continue
        xy = np.concatenate([v for _,v in points[key]])
        offset = np.asarray(m['assembled_origin_east_up_south_m'])+a['translation_in_assembled_m']
        (before,n0),(after,n1) = [paved_heights(trimesh.load_scene(p/a['glb'],process=False),offset,xy)
                                  for p in (base,out)]
        start = 0
        for fid,v in points[key]:
            part = slice(start,start+len(v))
            u,w = before[part],after[part]
            finite = np.isfinite(u)&np.isfinite(w)
            rows.append(dict(way=fid,tile=key,samples=len(v),coverage_changed=int((np.isfinite(u)!=np.isfinite(w)).sum()),
                             multiple_before=int((n0[part]>1).sum()), multiple_after=int((n1[part]>1).sum()),
                             max_height_change_m=float(max(abs(u[finite]-w[finite]),default=0))))
            start += len(v)
    report.write_text(json.dumps(dict(changed_tiles=changes,rows=rows),indent=2)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
