"""Inspect Campbell governance with the same source kit objects used before plan_recesses."""
import copy
import json

from build_pilot import kits
from campus_kits import expand
from facade_detail import recessed_kits
from worldblox.architectural_materials import refined_kit

from check_host import fixture, HERE
from native_campbell_colonnade import STOCK, campbell_colonnade_stock_ids

origin,_,_,placements,*_=fixture()
local=HERE/"preplan-assets"
local.mkdir(exist_ok=True)
templates=refined_kit(expand(kits(local),art_directed=True))
mouths=recessed_kits(templates)
results={}
for preserve_door_kind in (False,):
    base=[]
    for source in placements:
        placement=copy.deepcopy(source)
        kind=placement["kit"].removeprefix("Inset-")
        if kind.endswith("Entry") and not preserve_door_kind:
            kind="Entry"
        placement["kit"]=kind
        base.append(placement)
    assert all(p["kit"] in templates for p in base), sorted({p["kit"] for p in base if p["kit"] not in templates})
    assert all(not p["kit"].startswith("Inset-") for p in base)
    names=campbell_colonnade_stock_ids(base,origin,templates)
    assert names==STOCK
    results[str(preserve_door_kind)]={"normalized_entry_names":not preserve_door_kind,
                                    "checked_ids":sorted(names),"same_source_kits":True}
(HERE/"preplan-stock.json").write_text(json.dumps(results,indent=2)+"\n")
print(json.dumps(results,indent=2))
