"""Compare all existing V4 packed payloads to the Hearst material prototype."""
import json

import numpy as np
from benchmark_native import geometry_columns, load_place, once
from inspect_native import HERE, ROOT, TARGET, DONOR


def independently_check():
    original,original_placements,old_blobs,original_images,original_runtime=load_place(once(ROOT))
    patched,patched_placements,new_blobs,new_images,new_runtime=load_place(once(HERE/"proof-campus"))
    assert original_placements==patched_placements
    assert original_images==new_images
    assert original_runtime==new_runtime
    assert old_blobs.keys()==new_blobs.keys()
    used_old={part["node"]:part for part in original["meshes"] if part["node"] in {TARGET,DONOR}}
    used_new={part["node"]:part for part in patched["meshes"] if part["node"] in {TARGET,DONOR}}
    key=used_old[TARGET]["key"]
    changes=[blob_key for blob_key in old_blobs if old_blobs[blob_key]!=new_blobs[blob_key]]
    assert changes==[key]
    assert used_new[TARGET]["maps"]==used_old[DONOR]["maps"]
    assert len(used_old[TARGET]["counts"])==4 and len(used_new[TARGET]["counts"])==3
    assert {k:v for k,v in used_new[TARGET].items() if k not in {"counts","maps"}}=={
           k:v for k,v in used_old[TARGET].items() if k not in {"counts","maps"}}
    before=geometry_columns(used_old[TARGET],old_blobs[key])
    after=geometry_columns(used_new[TARGET],new_blobs[key])
    assert np.array_equal(before[0],after[0]) and np.array_equal(before[1],after[1])
    unchanged_meta=[p for p in original["meshes"] if p["node"]!=TARGET]
    assert unchanged_meta==[p for p in patched["meshes"] if p["node"]!=TARGET]
    context=[p["node"] for p in unchanged_meta if "w24024353" in p["node"]]
    batch={"changed_geometry_buffers":changes,"other_geometry_buffers_identical":len(old_blobs)-1,
           "preserved_existing_material_maps":len(new_images),"unchanged_runtime_blocks":len(new_runtime),
           "unchanged_procedural_modules":len(original_placements["modules"]),
           "same_world_triangles":len(after[0]),"position_and_normal_corners_identical":True,
           "untouched_hearst_nodes":context}
    (HERE/"independent-payload-audit.json").write_text(json.dumps(batch,indent=2)+"\n")
    print(json.dumps(batch,indent=2))


if __name__=="__main__":
    independently_check()
