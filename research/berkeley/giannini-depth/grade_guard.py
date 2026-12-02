"""Reuse the unchanged W09 grader for its source-free-space variant and both placements."""

from importlib import import_module

import trimesh
from construct import HERE, OUT, transform, w06
from evaluate import areal_support, get_meshes, ray_checks, score

wgrade = import_module("grade")  # W06 module path is installed by construct


def asset(path, digest):
    if w06.digest(path) != digest:
        raise ValueError("Changed sealed export")
    return trimesh.load(path, force="scene").to_geometry()


def main():
    reg = w06.read(w06.HERE / "construction.json")
    meshes = get_meshes(reg)
    guarded = w06.read(HERE / "guard-construction.json")
    meshes["guarded"] = asset(OUT / "stereo-gap-guarded.glb", guarded["guarded_sha256"])
    axes, off = transform(reg)
    tris = {k: (v.triangles - off) @ axes.T for k, v in meshes.items()}
    rec, ids, xyz, good = w06.load_split()
    hold = (ids % 5 == 0) & good
    q = w06.local_xyz(xyz[hold], reg)
    ok = w06.eligibility(q, reg)
    references = {"withheld_same_capture_tracks": w06.pool(q[ok], 0.10)}
    for label in ("primary_lidar", "evaluation_only_lidar"):
        references[label] = wgrade.airborne(label, reg)
    scores = {k: score(ref, tris, "guarded") for k, ref in references.items()}
    local = {
        k: trimesh.Trimesh((v.vertices - off) @ axes.T, v.faces, process=False)
        for k, v in meshes.items()
    }
    rays = ray_checks(rec, ids[hold][ok], q[ok], local, reg, "guarded")

    # The W06 registration grader keeps original world sites and changes only physical placement.
    anchored = {}
    geo = w06.read(w06.HERE / "geographic-fit.json")
    for k in ("map-flat", "support-flat", "native-relief"):
        anchored[k] = asset(w06.ROOT / (k + "-anchored.glb"), geo["exports"][k])
    for k, name in [("stereo-gap", "placement"), ("guarded", "guard-placement")]:
        saved = "stereo-gap-guarded" if k == "guarded" else k
        receipt = w06.read(HERE / (name + ".json"))
        anchored[k] = asset(OUT / (saved + "-anchored.glb"), receipt["anchored_sha256"])
    anchored_tris = {k: (v.triangles - off) @ axes.T for k, v in anchored.items()}
    w06.write(
        HERE / "guard-results.json",
        {
            "construction_sha256": w06.digest(HERE / "guard-construction.json"),
            "area": {k: areal_support(v, reg) for k, v in tris.items()},
            "grades": scores,
            "held_camera_rays": rays,
            "five_control_registration_fixed_laser_sites": {
                k: score(ref, anchored_tris, "guarded")
                for k, ref in references.items()
                if k.endswith("lidar")
            },
        },
    )
    print(
        scores["withheld_same_capture_tracks"]["guarded"],
        rays["methods"]["guarded"],
        flush=True,
    )


if __name__ == "__main__":
    main()
