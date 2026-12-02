"""Grade roof elevation on independent planar returns and the sampled path-view skyline."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights

base, trial = map(Path,sys.argv[1:3])
campus = '--campus' in sys.argv
transfer = '--transfer' in sys.argv
coverage = json.loads(Path(__file__).with_name('campus-coverage.json' if campus else 'transfer-coverage.json' if transfer else 'coverage.json').read_bytes())
camera = json.loads((trial/'cameras.json').read_bytes())[1]
origin = np.array(json.loads((base/'manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
eye = np.array(camera['eye']) + origin
report = {}
control_valid = {}
for folder in (base,trial):
    scene = trimesh.load(folder/'campus.glb',process=False)
    rows = {}
    for fid,notes in coverage.items():
        pts = np.load(Path('.cache/return-roofs-campus' if campus else '.cache/return-roofs-transfer' if transfer else '.cache/return-roofs') / f'{fid}-reference.npy')
        nodes = [n for n in scene.graph.nodes_geometry if '_'+fid+'_' in n and n.endswith('_building')]
        heights = np.full(len(pts),np.nan)
        for node in nodes if len(pts) else []:
            tr,key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(tr)
            mesh.apply_translation(origin)
            heights = np.fmax(heights,mesh_heights(mesh,pts[:,:2]))
        valid = np.isfinite(heights)
        if folder == base:
            control_valid[fid] = valid
        elif not np.array_equal(valid,control_valid[fid]):
            raise ValueError(f"Different mesh coverage for {fid}")
        z,truth = heights[valid],pts[valid,2]
        if not len(z):
            rows[fid] = dict(valid=0)
            continue
        row = dict(valid=len(z),mae_m=float(np.abs(z-truth).mean()),bias_m=float(np.mean(z-truth)),
                   p90_abs_m=float(np.quantile(abs(z-truth),.9)),max_mesh_sample_m=float(z.max()),
                   max_ref_sample_m=float(truth.max()))
        if notes['reference']['name']=='Senior Hall':
            delta = pts[valid,:2] - eye[[0,2]]
            bearing = np.floor(np.degrees(np.arctan2(delta[:,1],delta[:,0]))).astype(int)
            distance = np.linalg.norm(delta,axis=1)
            predicted,actual = [np.degrees(np.arctan2(h-eye[1],distance)) for h in (z,truth)]
            diffs = [predicted[bearing==b].max()-actual[bearing==b].max() for b in np.unique(bearing)]
            row.update(bearing_bins=len(diffs),visible_sample_skyline_mae_deg=float(np.abs(diffs).mean()),
                       visible_sample_skyline_peak_error_deg=float(np.max(np.abs(diffs))))
        rows[fid] = row
    report[folder.name] = rows
Path(__file__).with_name('campus-risk-grade.json' if '--risk' in sys.argv else 'campus-screened-grade.json' if '--screened' in sys.argv else 'campus-gap-grade.json' if '--fillgaps' in sys.argv else 'campus-grade.json' if campus else 'transfer-preserve-grade.json' if '--preserve' in sys.argv else 'transfer-grade.json' if transfer else 'grade.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
