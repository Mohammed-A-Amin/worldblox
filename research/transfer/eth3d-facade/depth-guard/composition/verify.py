"""Cross-check the shared coordinate sets and beam endpoints against original scanner rows."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "facade-view-coverage"))
from survey import station_data

from build import BASE, HERE, METHOD, ROOT, K, digest, fingerprint, read, scene_asset


def main():
    result = read(HERE / "results.json")
    seal = read(HERE / "seal.json")
    old = scene_asset(BASE / "final-surface/facade")
    new = scene_asset(ROOT / "final-surface/facade")
    assert digest(HERE / "seal.json") == result["seal_sha256"]
    for version, scene in [("before", old), ("after", new)]:
        manifest, glb, _ = scene
        for key in glb.graph.nodes_geometry:
            assert fingerprint(glb, key) == seal["nodes"][key][version]
        i = 0 if version == "before" else 1
        assert (
            sum(x["methods"][METHOD]["triangles"] for x in manifest["patches"])
            == result["total_before_after_triangles"][i]
        )
    for station, record in result["stations"].items():
        f = ROOT / f"{Path(station).stem}-world-sites.npz"
        assert digest(f) == record["site_arrays_sha256"]
        path, raw, T = station_data(ROOT.parents[1] / "facade/dslr_scan_eval", station)
        assert digest(path) == record["reference"]["station_sha256"]
        with np.load(f, allow_pickle=False) as ar:
            counts = []
            for k in K:
                p = record["patches"][k]["common_reference"]
                basis = np.array(p["basis"])
                truth, a, b = ar[k + "_reference_before_after"].T
                local = (ar[k + "_world_xyz"] - p["origin"]) @ basis.T
                np.testing.assert_allclose(
                    local[:, :2], (ar[k + "_cell_ij"] + 0.5) * 0.04, atol=1e-9, rtol=0
                )
                np.testing.assert_allclose(local[:, 2], truth, atol=1e-9, rtol=0)
                assert len(np.unique(ar[k + "_cell_ij"], axis=0)) == len(truth)
                ids = ar[k + "_beam_raw_ply_index"]
                ranges, old_advance, new_advance = ar[
                    k + "_beam_measured_range_and_advances"
                ].T
                vec = np.array(raw[ids], float) @ T[:3, :3].T
                np.testing.assert_allclose(
                    np.linalg.norm(vec, axis=1), ranges, atol=1e-8, rtol=0
                )
                np.testing.assert_allclose(
                    vec, ranges[:, None] * ar[k + "_beam_unit_world"], atol=1e-8, rtol=0
                )
                counts.append(
                    [
                        len(truth),
                        np.count_nonzero(abs(a - truth) <= 0.05),
                        np.count_nonzero(abs(b - truth) <= 0.05),
                        len(ids),
                        np.count_nonzero(old_advance > 0.08),
                        np.count_nonzero(new_advance > 0.08),
                    ]
                )
        total = record["all_patch_assignments"]
        d = total["depth"]
        beams = total["beams"]
        expected = [
            d["before"]["observed"],
            d["before"]["correct_within_5cm"],
            d["after"]["correct_within_5cm"],
            beams["supported_through_rays"],
            beams["before_early_over_8cm"],
            beams["after_early_over_8cm"],
        ]
        np.testing.assert_array_equal(np.sum(counts, axis=0), expected)
        print(station, expected, flush=True)
    print(
        "Verified 35 node fingerprints in each GLB, both fixed depth lattices, original raw beam endpoints and paired score totals."
    )


if __name__ == "__main__":
    main()
