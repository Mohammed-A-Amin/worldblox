import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def test_three_textureless_views_yield_empty_metric_tracks(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    script = (
        Path(__file__).resolve().parents[1] / "research/transfer/eth3d-openings/fit.py"
    )
    spec = importlib.util.spec_from_file_location("calibrated_facade_fit", script)
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    monkeypatch.setattr(fit, "DATA", tmp_path)
    folder = tmp_path / "images/dslr_images_undistorted"
    folder.mkdir(parents=True)
    names = ["a.jpg", "b.jpg", "c.jpg"]
    observations = {}
    for name in names:
        file = folder / name
        Image.new("RGB", (64, 48), (97, 97, 97)).save(file)
        observations[name] = {
            "size": [64, 48],
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        }
    cvs = {k: {"P": np.column_stack([np.eye(3), np.zeros(3)])} for k in names}
    points, pairs = fit.ties(names, cvs, observations)
    assert points.shape == (0, 3)
    assert len(pairs) == 3
    assert all(v == {"mutual_matches": 0, "triangulated": 0} for v in pairs.values())
