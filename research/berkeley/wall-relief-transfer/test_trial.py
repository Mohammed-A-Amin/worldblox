"""Metric frame and packed-receipt checks for the Berkeley transfer experiment."""

import gzip
import hashlib

import numpy as np
import trial


def test_oblique_trace_roundtrips_raw_east_south_and_absolute_elevation():
    direction = np.array([0.8, 0.6])
    outward = np.array([0.6, -0.8])
    edge = {
        "id": "demo",
        "parent": "source",
        "start": [400.0, 200.0],
        "axis": direction,
        "outward": outward,
    }
    fit = {
        "mid_m": 12.0,
        "offset_m": -0.25,
        "slope": 0.09,
        "along_support_m": [2.0, 24.0],
    }
    a = np.array([5.0, 9.0, 12.0, 18.0])
    n = np.array([-0.90, -0.62, -0.23, 0.22])
    z = np.array([104.4, 104.2, 103.0, 104.7])
    ground = lambda xy: np.full(len(xy), 100.0)
    raw = np.column_stack([a, n, z - 100.0, z])
    coordinates = trial.coordinates(raw, fit)
    assert len(coordinates) == len(raw)
    patch = trial.select_patch(coordinates, fit, edge, ground)
    relative = coordinates.copy()
    relative[:, :2] -= patch["lower"]
    xyz = np.asarray(patch["origin"]) + relative @ np.asarray(patch["basis"])
    expected_xz = edge["start"] + a[:, None] * direction + n[:, None] * outward
    np.testing.assert_allclose(
        xyz,
        np.column_stack([expected_xz[:, 0], -expected_xz[:, 1], z]),
        rtol=0,
        atol=1e-10,
    )


def test_durable_receipt_matches_uncompressed_audit():
    receipt = trial.read(trial.HERE / "results.json")
    raw = gzip.decompress((trial.HERE / "per-patch.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == receipt["per_patch_sha256"]
