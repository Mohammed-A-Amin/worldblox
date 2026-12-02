"""Rebuild all surface variants from the frozen photo geometry into an isolated output tree."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import clean_edges
import fill
import relief
import simplify
from experiment import HERE, OUT, read, write_json


def replay(region):
    expected = OUT.resolve()
    checks = []
    with TemporaryDirectory(prefix="surface-replay-", dir=expected) as temp:
        dest = Path(temp)
        for src in expected.glob("survey-" + region + "-*-local.json"):
            (dest / src.name).symlink_to(src)
        (dest / "meshopt-tool").symlink_to(
            expected / "meshopt-tool", target_is_directory=True
        )
        for module in (relief, fill, simplify, clean_edges):
            module.OUT = dest
        relief.build(region)
        simplify.simplify(region)
        fill.construct(region)
        simplify.simplify(region, hierarchy=True)
        clean_edges.clean(region)
        for stage in ("relief", "simplified", "filled", "final-surface"):
            new = read(dest / stage / region / "manifest.json")
            old = read(expected / stage / region / "manifest.json")
            if new["sha256"] != old["sha256"] or new["patches"] != old["patches"]:
                raise ValueError("Replayed geometry or support differs in " + stage)
            checks.append(
                {
                    "stage": stage,
                    "assets": len(new["sha256"]),
                    "patches": len(new["patches"]),
                    "mesh_hashes": new["sha256"],
                }
            )
    write_json(HERE / ("replay-" + region + ".json"), checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("region", choices=("courtyard", "facade"))
    replay(p.parse_args().region)
