"""Freeze the native-specific guards using the packed campus readback."""
import json
from pathlib import Path

import numpy as np
import trimesh

import inspect_archive as src
from grade_overlap import NATIVE, HERE, BASE, local_patch
from inspect_archive import depths
from replay import TARGET

src.NATIVE=NATIVE
origin,meters,bodies,placements,_=src.native()
review=json.loads((BASE/"review.json").read_text())
evidence=json.loads((HERE/"verification.json").read_text())
former={p["id"]:p for p in placements}
keys=("feature","kit","wall","xyz","along","widthScale","heightScale","depthScale")
stock={p["id"]:{k:former[p["id"]][k] for k in keys} for p in evidence["proposed_suppressions"]}
patch=local_patch(origin)
probes={}
for role,mesh in patch.items():
    centers=np.array([p.bounds.mean(axis=0)[[0,2]] for p in mesh.split(only_watertight=False)])
    probes[role] = np.c_[centers,depths(bodies["Collision-"+TARGET],centers)].round(8).tolist()
control={"feature":"r94099","tile":review["transform"]["native_tile"],
         "source":review["source"],"archive_trials":review["archive_trials"],
         "asset_sha256":evidence["asset_sha256"],"coordinate_transform":review["transform"],
         "portal_stations_m":[r["stations_m"] for r in review["measurements"]],
         "threshold_elevation_m":75.0,"source_native_proxy_probes_m":probes,
         "stock_sash_placements":stock,
         "retained_mapped_detail":evidence["older_baked_detail"],
         "retained_baked_policy":"Measured tolerance is scoped to the lower edge of the center door; keep both assemblies."}
path=Path("research/berkeley/accuracy-pilot/native-valley-portal-controls.json")
path.write_text(json.dumps(control,indent=2,allow_nan=False)+"\n")
