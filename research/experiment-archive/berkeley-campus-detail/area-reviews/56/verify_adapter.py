"""Verify a staged optional Bancroft replay against the independently graded package."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from audit_native_walls import once, read_manifest
from benchmark_native import load_place
from native_bancroft_eave import replay_bancroft_eave
from surveyed_crossings import checksum
from worldblox.export import write_json


OUT = Path(__file__).resolve().parent
V2 = OUT.parents[1] / "ground-photo-campus-v2"
original = once(V2)
accepted = OUT / "Bancroft East Eave Candidate.rbxlx"
with TemporaryDirectory(prefix="worldblox-bancroft-replay-") as workspace:
    path = Path(workspace) / original.name
    conversion = path.with_name("conversion.json")
    shutil.copyfile(original, path)
    shutil.copyfile(original.with_name("conversion.json"), conversion)
    evidence = replay_bancroft_eave(path, read_manifest(V2), OUT)
    verified = load_place(path)
    expected = load_place(accepted)
    assert verified == expected
    sidecar = json.loads(conversion.read_text())
    assert sidecar == {"place": path.name, **verified[0]}
    changed_place, changed_sidecar = checksum(path), checksum(conversion)
    try:
        replay_bancroft_eave(path, read_manifest(V2), OUT)
    except ValueError as exc:
        assert "source mesh" in str(exc)
    else:
        raise AssertionError("An already-patched Bancroft source unexpectedly passed the exact input guard")
    assert (checksum(path), checksum(conversion)) == (changed_place, changed_sidecar)
    evidence["matches_graded_package_geometry_runtime_and_recipe"] = True
    evidence["repeat_guard_keeps_outputs_intact"] = True
    write_json(OUT / "optional-replay-verification.json", evidence)
    print(json.dumps(evidence, indent=2), flush=True)
