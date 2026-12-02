"""Compare final mesh readbacks on the same route lanes and held survey bins."""
import json
from pathlib import Path
import sys
import numpy as np


def grade(file):
    r=json.loads(file.read_bytes())
    d=np.array(r["distance_m"])
    z=np.array(r["lanes_m"])
    delta=np.abs(np.diff(z))
    near=abs(d[:-1])<.26
    path=np.asarray(r["flights"]["primary"])
    held=(np.floor(path[:,0]/.5).astype(int)%2==1)&(path[:,0]<8.5)
    local=path[:,0]<12
    near_dirt=(d[:-1]>=.1)&(d[:-1]<1)
    return dict(join_max_change_per_10cm_m=delta[:,near].max(axis=1).tolist(),
                first_metre_path_max_grade=float(delta[:,near_dirt].max()/.1),
                held_points=int(held.sum()),held_mae_m=float(abs(path[held,3]-path[held,4]).mean()),
                within12m_mae_m=float(abs(path[local,3]-path[local,4]).mean()),
                older_ground_points=len(r["flights"]["older"]))


if __name__=="__main__":
    print(json.dumps({p.stem:grade(p) for p in map(Path,sys.argv[1:])},indent=2))
