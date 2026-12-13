import json
from pathlib import Path

import numpy as np
import trimesh

from benchmark_native import once
from check_steps import GROUND, ROWS, TREAD, grade, packed, surf
from worldblox.experiment import mesh_heights

HERE=Path(__file__).resolve().parent
source=once(HERE.parents[2]/"ground-photo-campus-v7-verified")
candidate=HERE/"bancroft-steps-candidate.rbxlx"
stock=packed(source)[-1]
staged=packed(candidate)[-1]
before=grade(stock)
after=grade(staged)
raw=surf(staged,TREAD)
flipped=trimesh.Trimesh(vertices=raw.vertices,faces=raw.faces[:,::-1],process=False)
underside=mesh_heights(flipped,ROWS[:,:2])
affected=before["ground"]-after["ground"]>.001
new_support=after["ground"]-underside
assert np.isfinite(underside[affected]).all()
assert np.min(new_support[affected])>=-.002
assert np.all(after["ground"] <= before["ground"]+.00025)
result=dict(survey_repeat_probes=int(len(ROWS)),probes_with_active_cut=int(affected.sum()),
            supported_tread_underside=int((np.isfinite(underside)&affected).sum()),
            min_native_cut_ground_overlap_tread_m=float(new_support[affected].min()),
            context_target_names={name:[part["node"] for part,_,_ in entries[:2]] for name,entries in staged.items()})
(HERE/"tread-support.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
