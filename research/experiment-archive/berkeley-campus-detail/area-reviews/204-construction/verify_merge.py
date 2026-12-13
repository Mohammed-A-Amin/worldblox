import json
from pathlib import Path

from merge_checked_native import additions, field, index_layout, layout, open_mapping, scoped_ids
from native_grinnell_crossing import digest

here=Path(__file__).resolve().parent
receipt_path=here/"receipt.json"
receipt=json.loads(receipt_path.read_text())
spec=receipt["merge_spec"]
baseline=Path(spec["baseline"])
patch=Path(spec["patch"])
assert digest(baseline)==receipt["baseline_sha256"]
assert digest(patch)==spec["patch_sha256"]
with open_mapping(baseline) as base, open_mapping(patch) as candidate:
    root=field(base,"manifest")[2]
    running=field(base,"manifest")[2]
    new=field(candidate,"manifest")[2]
    _,_,images,changed=additions(running,root,new,base,base,candidate,spec)
    assert len(changed)==3 and not images
    assert not scoped_ids(index_layout(layout(base)),candidate,spec.get("placements"))
receipt["validation"]["merge_dry_run"]=changed
receipt_path.write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(changed,indent=2))
