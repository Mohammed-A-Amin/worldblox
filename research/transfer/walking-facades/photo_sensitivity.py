"""Measure how individual perspective controls influence reconstructed opening positions."""
import json
from pathlib import Path

import numpy as np

from photo_plane import fit


def bounds(controls):
    return np.array([item["bounds"] for item in fit(controls)["inferred_openings"]])


def compare(controls):
    reference = bounds(controls)
    trials = []
    for family in ("horizontal_segments", "vertical_segments"):
        segments = controls[family]
        for index in range(len(segments)):
            reduced = {**controls, family: segments[:index] + segments[index + 1:]}
            try:
                delta = bounds(reduced) - reference
            except ValueError as error:
                trials.append(dict(family=family, index=index, error=str(error)))
                continue
            centers = (delta[:, :2] + delta[:, 2:]) / 2
            trials.append(dict(family=family, index=index,
                               center_shift_m=np.linalg.norm(centers, axis=1).tolist(),
                               signed_size_change_m=(delta[:, 2:] - delta[:, :2]).tolist()))
    return trials


if __name__ == "__main__":
    controls = Path(__file__).with_name("davis-photo-controls.json")
    print(json.dumps(compare(json.loads(controls.read_bytes())), indent=2))
