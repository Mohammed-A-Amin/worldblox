"""Reconstruct into scratch, regrade, and verify the experimental seals without writing to them."""

import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import construct
import numpy as np
import score
from construct import HERE, OUT, w06

GRADE_SHA256 = "8e03b5cc20ed458bc142dde0557cee5226e3408fa5bbb0427f7680ed0a97058e"


def preserved_hashes():
    files = [HERE / "results.json"]
    for mode in ("A", "B"):
        files.append(HERE / f"{mode}-construction.json")
        files.extend((OUT / mode).glob("*.glb"))
    return {str(p.resolve().relative_to(HERE.parents[2])): w06.digest(p) for p in files}


def check_blind_grader(results):
    """Compare a separate reviewer's direct projection of the reread GLB at source resolution."""
    for mode in ("W12", "A", "B"):
        name = "w12" if mode == "W12" else mode
        independent = w06.read(HERE / f"fresh-{name}-grade.json")
        assert independent["labels_sha256"] == w06.digest(HERE / "fresh-42.json")
        assert independent["glb_sha256"] == results["candidate_glb_sha256"][mode]["w06"]
        for side in ("mouth", "rear"):
            grade = results["views"]["42"][mode]["totals"][side]
            blind = independent[side]
            assert grade["eligible"] == blind["eligible"]
            assert grade["eligible"] - grade["scored"] == blind["missing"]
            assert grade["within_5"] == blind["within_5px_including_missing"]
            np.testing.assert_allclose(
                grade["mean_px"], blind["mean_px_on_emitted"], atol=1e-8, rtol=0
            )


def main():
    sealed = preserved_hashes()
    assert w06.digest(HERE / "results.json") == GRADE_SHA256
    with TemporaryDirectory(dir=OUT, prefix="replay-") as tmp:
        scratch = Path(tmp)
        with patch.object(construct, "OUT", scratch):
            for mode, filename in [("A", "anchor.json"), ("B", "outer.json")]:
                rebuilt = construct.make(mode)
                original = w06.read(HERE / f"{mode}-construction.json")
                rebuilt.pop("runtime_s")
                original.pop("runtime_s")
                assert rebuilt == original, f"Construction differs for {mode}"
                drawn = w06.read(HERE / filename)
                n_marks = sum(np.asarray(coords).size // 2 for coords in drawn.values())
                assert n_marks == rebuilt["anchor_marks"]
        with patch.object(score, "OUT", scratch), redirect_stdout(io.StringIO()):
            score.main(scratch / "results.json")
        replayed_hash = w06.digest(scratch / "results.json")
        assert replayed_hash == GRADE_SHA256, f"Grade differs: {replayed_hash}"
        check_blind_grader(w06.read(scratch / "results.json"))
    assert preserved_hashes() == sealed
    receipt = {
        "place": "Giannini central entrance only",
        "grade_original_and_isolated_replay_sha256": replayed_hash,
        "original_files_verified_before_and_after": sealed,
        "construction_reproduced_except_wall_clock_runtime": ["A", "B"],
        "camera_42_independent_grader": "All six denominators, missing and <=5px counts exact; mean pixel error within 1e-8 for each.",
        "blind_labels_sha256": {
            "225": w06.digest(score.W12 / "independent-225.json"),
            "42": w06.digest(HERE / "fresh-42.json"),
            "218_secondary": w06.digest(HERE / "held-218.json"),
        },
    }
    w06.write(HERE / "replay.json", receipt)
    print(
        "Verified unchanged sealed files, two reconstructed arms, four identical GLBs, independent grades and grade SHA256",
        replayed_hash,
    )


if __name__ == "__main__":
    main()
