"""Check the decision receipt against source files, exported vertices and the final independent grade."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import trimesh

from views import OUT, file, name, read, write


def main():
    records = read("views.json")
    valid = {}
    for i, r in records.items():
        assert sha256(file(int(i)).read_bytes()).hexdigest() == r["sha256"]
        valid[int(i)] = r["sha256"]
    for r in read("supplement.json"):
        assert sha256(file(r["i"]).read_bytes()).hexdigest() == r["sha256"]
        valid[r["i"]] = r["sha256"]
    new = []
    for name_ in ("extra-camera.json", "union-camera.json", "selection-camera.json"):
        i = read(name_)["index"]
        p = OUT / "audit" / name(i)
        valid[i] = sha256(p.read_bytes()).hexdigest()
        new.append(i)
    assert len(valid) == 14 and len(set(valid.values())) == 14
    chosen = read("selection-geometry.json")
    src = Path(chosen["glb"])
    assert sha256(src.read_bytes()).hexdigest() == chosen["glb_sha256"]
    scene = trimesh.load(src, force="scene", process=False)
    rows = chosen["geometry"]
    assert len(scene.geometry) == len(rows) == 5
    for r in rows:
        mesh = scene.geometry[r["id"]]
        assert len(mesh.faces) == 2 and np.allclose(
            mesh.vertices, np.array(r["multi"]), atol=1e-6
        )
        assert len(r["matches"]) >= 2
    hold = {204, 251, *new}
    for f in ("selection-paired-geometry.json", "selection-union-geometry.json"):
        used = read(f)["supporting_camera_observations"]
        assert not hold.intersection(int(v) for v in used)
    e = read("selection-evaluation.json")
    g = e["evaluation"]["selection"]
    assert sum(len(r["matches"]) for r in g.values()) == 7
    assert sum(r["labels"] for r in g.values()) == 13
    assert sum(r["scored_proposals"] for r in g.values()) == 7
    assert {r["label"] for r in g[str(e["new_pose"])]["matches"]} == {"left", "right"}
    write(
        "verification.json",
        {
            "distinct_original_image_hashes": valid,
            "original_jpegs": len(valid),
            "verified_final_opening_meshes": len(scene.geometry),
            "retained_target_view_matches": 7,
            "complete_visible_observations": 13,
            "fresh_pose": e["new_pose"],
            "excluded_source_rays_in_each_final_geometry": sorted(hold),
            "glb_sha256": chosen["glb_sha256"],
        },
    )
    print(
        "Verified 14 original JPEG identities, five disjoint evaluation frames, five 3D meshes and 7/13 matched opening observations."
    )


if __name__ == "__main__":
    main()
