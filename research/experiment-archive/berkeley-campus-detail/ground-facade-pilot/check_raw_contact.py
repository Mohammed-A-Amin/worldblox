from pathlib import Path
import numpy as np
from shapely import STRtree
from audit_native_walls import native_walls, read_manifest
from benchmark_native import once
from facade_detail import cut_openings
from ground_photo_facades import BANCROFT,read,recorded_geometry

p=Path("build/berkeley-native-p516")
r=read(BANCROFT)
origin=np.asarray(read_manifest(p)["assembled_origin_east_up_south_m"])
edge=read(Path('build/wall-observability/edges.json'))["features"][r["edge"]]
frame,scope,meshes,receipt=recorded_geometry(r,edge,origin)
full,_=native_walls(once(p),{r["feature"]},origin,.28,include_modules=False)
mesh=full[r["feature"]].apply_translation(-origin)
_,area=cut_openings(mesh,np.eye(4),[(frame,[scope],STRtree([scope]))])
print("Contact area for stock P516 (native layout has already cut some prior openings)", area, "target", scope.area, flush=True)
