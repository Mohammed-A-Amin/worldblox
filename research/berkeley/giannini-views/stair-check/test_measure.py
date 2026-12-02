import numpy as np
from pathlib import Path

import measure


def test_distorted_cameras_roundtrip_spanning_the_staircase(monkeypatch):
    # Three real camera poses from the Giannini run, without unused 2D feature tracks.
    monkeypatch.setattr(measure, "DATA", Path(__file__).with_name("test-calibration"))
    cams = measure.Cameras()
    xyz = np.array([-1.8, 0.15, -1.85])
    observations = {i: cams.project(i, xyz) for i in (157, 188, 230)}
    np.testing.assert_allclose(cams.triangulate(observations), xyz, atol=1e-8)
    for i, uv in observations.items():
        delta = xyz - cams.C[i]
        np.testing.assert_allclose(
            cams.ray(i, uv), delta / np.linalg.norm(delta), atol=1e-8
        )
