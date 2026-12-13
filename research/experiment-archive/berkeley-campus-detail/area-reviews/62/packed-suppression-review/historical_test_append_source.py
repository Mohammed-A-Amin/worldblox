"""Independently compare all native archives and runtime scripts around the Davis append."""
import argparse
from pathlib import Path
import json

from benchmark_native import load_place
from native_davis_west import NODE, STOCK, append_davis_west


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("asset",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    receipt=append_davis_west(args.source,args.destination,args.asset)
    pre,old_placements,deps,old_images,old_runtime=load_place(args.source)
    post,new_placements,props,new_images,new_runtime=load_place(args.destination)
    assert len(post["meshes"])==len(pre["meshes"])+1
    assert post["meshes"][:-1]==pre["meshes"]
    appended=post["meshes"][-1]
    assert appended["node"]==NODE and appended["faces"]==12 and not appended["walkable"]
    assert set(props)-set(deps)=={appended["key"]}
    assert all(props[key]==blob for key,blob in deps.items())
    assert old_images==new_images and old_runtime==new_runtime
    assert [mod for mod in old_placements["modules"] if mod["id"] not in STOCK]==new_placements["modules"]
    assert old_placements["views"]==new_placements["views"] and old_placements["kits"]==new_placements["kits"]
    try:
        append_davis_west(args.source,args.destination,args.asset)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Adapter allowed replacing an existing artifact")
    receipt.update(original_geometry_blobs_identical=len(deps),original_images_identical=len(old_images),
                   original_runtime_scripts_identical=len(old_runtime),no_clobber_guard=True)
    log=json.dumps(receipt,indent=2)+"\n"
    args.receipt.write_text(log)
    print(log,end="")


if __name__=="__main__":
    main()
