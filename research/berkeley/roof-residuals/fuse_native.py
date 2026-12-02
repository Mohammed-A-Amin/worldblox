"""Test a source-qualified native roof target with the original textured shell topology."""

import argparse
import json
from pathlib import Path

import trimesh
from evaluate import collect, fit_mesh, summarize

from worldblox.export import write_json
from worldblox.roof_fit import native_targets
from worldblox.street_review import verified_file


def experiment(candidates, output):
    archive = json.loads((candidates / "run.json").read_bytes())

    def fit(ident, mesh, xy, h, origin):
        row = archive["features"][ident]
        target = h.copy()
        supported = 0
        if len(h) >= 20 and row["status"] == "exported":
            path = candidates / "models" / (ident + ".glb")
            verified_file(path, row["sha256"])
            native = trimesh.load(path, force="mesh", process=False)
            native.apply_translation(origin)
            target, supported = native_targets(xy, h, native)
        result, state = fit_mesh(mesh, xy, target)
        state["corroborated_native_sites"] = supported
        return result, state

    rows, digest = collect(output, fit_case=fit)
    dev = [r for r in rows if r["split"] == "development"]
    return {
        "assembly_sha256": digest,
        "native_construction_snapshot": archive["construction_snapshot"],
        "features": rows,
        "groups": {
            s: summarize([r for r in rows if r["split"] == s], dev)
            for s in ("development", "evaluation", "buffer")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--assembly", type=Path, required=True)
    a = p.parse_args()
    if a.assembly.exists():
        raise FileExistsError(a.assembly)
    result = experiment(a.candidates, a.assembly)
    write_json(a.output, result)
    print(
        {s: g["robust_fit"]["mean_building_p90_m"] for s, g in result["groups"].items()}
    )
