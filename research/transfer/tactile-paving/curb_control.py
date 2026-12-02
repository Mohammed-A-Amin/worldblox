"""Build a matched Oakland control with the curb transition omitted."""
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

from worldblox import mapdata

original = mapdata._join_split_paths


def prior(ends, objects):
    return original({k: incident for k, incident in ends.items()
                     if all(signature[-1] != "crossing" for _, signature, _ in incident)}, objects)


if __name__ == "__main__":
    bounds = json.loads(Path("build/oakland-irregular-roof-creases/manifest.json").read_bytes())["bounds_wsen"]
    sys.argv = ["trial.py", "--irregular", "--bounds", *map(str, bounds), "--output", sys.argv[1]]
    with patch.object(mapdata, "_join_split_paths", prior):
        runpy.run_path("research/transfer/roof-creases/trial.py", run_name="__main__")
