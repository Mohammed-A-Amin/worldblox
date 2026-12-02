"""Identify the mesh supporting each skylight and check the surrounding plaza heights."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

from observe import lattice, outlines
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.survey import prepare_survey

folder = Path(sys.argv[1])
meta = json.loads((folder / 'manifest.json').read_bytes())
grid = Grid(meta['bounds_wsen'])
survey = prepare_survey(grid, Path('.cache/worldblox'), source='alameda')
sources = json.loads((folder / 'sources.json').read_bytes())['map']['responses_sha256']
areas = {}
for fid, polygon, tags in outlines(grid, sources):
    if 'fixme' not in tags:
        areas[fid, 'inside'] = lattice(polygon.buffer(-.35))
        areas[fid, 'surround'] = lattice(polygon.buffer(2).difference(polygon.buffer(.5)))
xy = np.concatenate(list(areas.values()))
scene = trimesh.load(folder / 'campus.glb', process=False)
support = np.full(len(xy), -np.inf)
glass = support.copy()
owner = np.full(len(xy), '', dtype=object)
for node in scene.graph.nodes_geometry:
    is_panel = '_skylight' in node
    tr, key = scene.graph[node]
    mesh = scene.geometry[key].copy()
    mesh.apply_transform(tr)
    mesh.apply_translation(meta['assembled_origin_east_up_south_m'])
    low, high = mesh.bounds[:, [0, 2]]
    selected = np.flatnonzero(((xy >= low) & (xy <= high)).all(axis=1))
    if not len(selected):
        continue
    values = mesh_heights(mesh, xy[selected])
    if is_panel:
        glass[selected] = np.fmax(glass[selected], values)
    else:
        higher = values > support[selected]
        support[selected[higher]] = values[higher]
        owner[selected[higher]] = node
current = survey.surface(*xy.T)
older = survey.reference_surface(*xy.T)
report = {}
offset = 0
for (fid, region), positions in areas.items():
    s = slice(offset, offset + len(positions))
    offset += len(positions)
    base, panel, old, new = support[s], glass[s], older[s], current[s]
    usable = np.isfinite(old + new) & np.isfinite(base)
    hidden = usable & np.isfinite(panel) & (panel < base - .01)
    def median(values):
        return float(np.median(values[usable])) if usable.any() else None
    report.setdefault(fid, {})[region] = dict(
        points=int(usable.sum()), supporting_nodes=dict(Counter(owner[s][usable])),
        hidden_by=dict(Counter(owner[s][hidden])),
        median_support_minus_older_m=median(base-old),
        median_newer_minus_older_m=median(new-old),
        median_newer_minus_support_m=median(new-base),
    )
Path(__file__).with_name('support-audit.json').write_text(json.dumps(report, indent=2)+'\n')
