"""Collect checked scene, roof, foundation and timing measurements for the Berkeley trials."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from worldblox.export import write_json

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_bytes())


def summarize_reviews(control, target, zones):
    def grades(folder):
        return {
            r["id"]: r
            for r in read(folder / "buildings.json")["features"]
            if r["id"] != "w24024509"
        }

    a, b = grades(control), grades(target)
    if a.keys() != b.keys():
        raise ValueError("Different building inventory")
    rows = []
    for ident, feat in a.items():
        g, h = [r["independent_roof"].get("screened", {}) for r in (feat, b[ident])]
        if g.get("reference_sites") != h.get("reference_sites") or g.get(
            "mesh_hits"
        ) != h.get("mesh_hits"):
            raise ValueError("Changed roof coverage")
        if g.get("status") == "measured" and h.get("status") == "measured":
            rows.append((ident, zones[ident], g["p90_absolute_m"], h["p90_absolute_m"]))
    groups = {}
    for key in ("all", "development", "evaluation", "buffer"):
        rr = [r for r in rows if key == "all" or r[1] == key]
        old, new = np.array([r[2:] for r in rr]).T
        groups[key] = {
            "scored": len(rr),
            "mean_p90_m": [old.mean(), new.mean()],
            "over_2m": [int((old > 2).sum()), int((new > 2).sum())],
            "new_over_2m": [r[0] for r in rr if r[2] <= 2 < r[3]],
            "resolved_over_2m": [r[0] for r in rr if r[3] <= 2 < r[2]],
            "improved_over_5cm": int((new < old - 0.05).sum()),
            "worsened_over_5cm": int((new > old + 0.05).sum()),
        }
    summary = read(target / "summary.json")
    return {
        "assembly_sha256": summary["assembly_sha256"],
        "groups": groups,
        "independent_reference_hits": sum(
            f["independent_roof"].get("screened", {}).get("mesh_hits", 0)
            for f in b.values()
        ),
        "tiles": summary["tiles"],
        "work_items": summary["work_items"],
        "scale": {k: v for k, v in summary["scale"].items() if not isinstance(v, dict)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    zones = {
        r["id"]: r["split"]
        for r in read(HERE.parent / "refinement-routing/results.json")["features"]
    }
    control = Path("build/constrained-ground-fit/guarded-control-review")
    folders = {
        "native_textured": "roofer-campus-textured",
        "foundation_checked": "roofer-campus-supported",
        "combined": "berkeley-campus-refined",
        "conservative": "berkeley-campus-conservative",
        "normal_compiler": "berkeley-survey-guided",
    }
    scene = {}
    for k, name in folders.items():
        folder = Path("build") / name
        scene[k] = summarize_reviews(control, folder / "review", zones)
        placement = read(
            folder
            / (
                "with-south-hall.json"
                if k == "normal_compiler"
                else "verified-placement.json"
            )
        )
        if scene[k]["assembly_sha256"] != placement["output_sha256"]:
            raise ValueError("Asset grade mismatch")
        scene[k]["gltf_validator"] = placement["khronos_gltf_validator"]
    native = {}
    for grade, dirname in (
        ("reduced", "screened"),
        ("raw", "raw-serial"),
        ("decimated", "decimated"),
        ("full-density", "full-density"),
    ):
        folder = Path("build") / ("roofer-campus-" + dirname)
        run = read(folder / "run.json")
        checked = read(folder / "validation.json")
        if set(checked) != {
            i for i, r in run["features"].items() if r["status"] == "exported"
        } or any(r["errors"] or r["warnings"] for r in checked.values()):
            raise ValueError("Incomplete validation")
        native[grade] = {
            k: run[k]
            for k in (
                "native_wall_seconds",
                "total_wall_seconds",
                "state_counts",
                "inputs",
                "binary_sha256",
            )
        }
        native[grade]["validated_exports"] = len(checked)
        native[grade]["validation_sha256"] = hashlib.sha256(
            (folder / "validation.json").read_bytes()
        ).hexdigest()
    write_json(args.output, {"native_packages": native, "scenes": scene})


if __name__ == "__main__":
    main()
