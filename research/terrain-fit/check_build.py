"""Bind ground and route checks to the two compiled campus assemblies."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from worldblox.export import write_json


def read(path):
    return json.loads(path.read_bytes())


def check(build, environment, routes):
    manifest = read(build / "manifest.json")
    with (build / manifest["assembly"]).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        digest != manifest["assembly_sha256"]
        or environment["assembly_sha256"] != digest
    ):
        raise ValueError("Environment and assembly differ")
    if {t["id"]: t["sha256"] for t in manifest["tiles"]} != routes["tile_glbs_sha256"]:
        raise ValueError("Routes and tile manifest differ")
    return {
        "assembly_sha256": digest,
        "independent_ground": environment["totals"]["terrain"]["independent_ground"],
        "groundcover_at_or_above": environment["totals"]["groundcover"][
            "at_or_above_ground"
        ],
        "routes": environment["totals"]["routes"],
        "quality": read(build / "quality.json"),
        "verification": read(build / "verification.json"),
    }


def findings(routes):
    return {
        (w["id"], w["kind"], v["tile"], v["east_m"], v["south_m"], v["state"])
        for w in routes["ways"]
        for v in w["findings"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    env1, env2 = (
        read(p)
        for p in (
            a.receipts / "baseline-environment.json",
            a.candidate / "campus-environment-grades.json",
        )
    )
    old, new = (read(a.receipts / (k + "-routes.json")) for k in ("baseline", "fitted"))
    for key in (
        "bounds_wsen",
        "source_responses_sha256",
        "max_sample_spacing_m",
        "burial_tolerance_m",
    ):
        if old[key] != new[key]:
            raise ValueError("Route sampling or sources changed")

    def keyed_ways(r):
        return {w["id"]: (w["kind"], sum(w["samples"].values())) for w in r["ways"]}

    if keyed_ways(old) != keyed_ways(new):
        raise ValueError("Different route coverage")
    was, now = findings(old), findings(new)
    validate = read(a.candidate / "gltf-validation.json")
    placed = read(a.candidate / "with-south-hall.json")
    with (a.candidate / "with-south-hall.glb").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != placed["output_sha256"]:
            raise ValueError("Mismatched landmark assembly")
    stats = {
        "baseline": check(a.baseline, env1, old),
        "candidate": check(a.candidate, env2, new),
        "ways": len(old["ways"]),
        "ways_with_findings_before": len({f[0] for f in was}),
        "ways_with_findings_after": len({f[0] for f in now}),
        "persistent": len(was & now),
        "resolved_by_kind": dict(Counter(v[1] for v in was - now)),
        "introduced_by_kind": dict(Counter(v[1] for v in now - was)),
        "tile_and_assembly_glbs_checked": len(validate),
        "gltf_errors": sum(r["errors"] for r in validate),
        "gltf_warnings": sum(r["warnings"] for r in validate),
        "landmark_assembly": placed,
    }
    write_json(a.output, stats)


if __name__ == "__main__":
    main()
