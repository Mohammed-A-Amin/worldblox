"""Replay the local Studio packer and audit all triangle corners across a generated region."""
import json
import sys
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

from scripts.preview_south_hall import pack_glb


if __name__=="__main__":
    root=Path(sys.argv[1])
    manifest=json.loads((root/"manifest.json").read_bytes())
    verify=run_path("research/transfer/paving-material/verify_place.py")["verify"]
    result=[]
    with TemporaryDirectory() as tmp:
        for tile in manifest["tiles"]:
            glb=root/tile["glb"]
            place=Path(tmp)/"tile.rbxlx"
            pack_glb(glb,place)
            check=verify(glb,place)
            assert check["source"]==tile["sha256"]
            result.append(dict(tile=tile["id"],**check))
    print(json.dumps(result,indent=2))
