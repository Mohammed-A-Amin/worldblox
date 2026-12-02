"""Separate within-epoch mesh error from disagreement between repeat surveys."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from worldblox.experiment import mesh_heights

root=Path(__file__).parent
folders=list(map(Path,sys.argv[1:]))
regressions=json.loads((root/'campus-summary.json').read_bytes())['largest_regressions']
report={}
for folder in folders:
    scene=trimesh.load(folder/'campus.glb',process=False)
    manifest=json.loads((folder/'manifest.json').read_bytes())
    origin=manifest['assembled_origin_east_up_south_m']
    rows={}
    for row in regressions:
        fid=row['id']
        pts,ref=[np.load(Path('.cache/return-roofs-campus')/f'{fid}-{role}.npy') for role in ['primary','reference']]
        dist,nearest=cKDTree(pts[:,:2]).query(ref[:,:2])
        # Compare surveys at identical one-metre cell centers.
        valid=dist<.01
        measured=np.full(len(ref),np.nan)
        for node in scene.graph.nodes_geometry:
            if '_'+fid+'_' not in node or not node.endswith('_building'):
                continue
            tr,k=scene.graph[node]
            mesh=scene.geometry[k].copy()
            mesh.apply_transform(tr)
            mesh.apply_translation(origin)
            measured=np.fmax(measured,mesh_heights(mesh,ref[:,:2]))
        valid &= np.isfinite(measured)
        if not valid.any():
            rows[fid]=dict(pairs=0)
            continue
        p,r,m=pts[nearest[valid],2],ref[valid,2],measured[valid]
        far = np.isfinite(measured) & (dist>=2)
        rows[fid]=dict(pairs=len(r),name=row['name'],beyond_2m_count=int(far.sum()),
                       beyond_2m_older_mae_m=float(np.abs(measured[far]-ref[far,2]).mean()) if far.any() else None,
                       survey_median_shift_m=float(np.median(p-r)),
                       survey_mae_m=float(np.abs(p-r).mean()),mesh_vs_primary_mae_m=float(abs(m-p).mean()),
                       mesh_vs_older_mae_m=float(abs(m-r).mean()))
    report[folder.name]=rows
(root/'campus-regressions.json').write_text(json.dumps(report,indent=2)+'\n')
