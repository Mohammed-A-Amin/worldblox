import numpy as np
from worldblox.wall_bands import fit_bands


def test_projects_only_where_band_is_ahead_of_wall():
    rows = []
    for s in np.arange(0.2, 15, 0.25):
        for h in [4.94, 5.0, 5.06]:
            rows.append([s, 0.48, h, 6, 1, 1])
        for h in [4.2, 4.45, 5.6, 5.85]:
            rows.append([s, 0.01, h, 6, 1, 1])
    points = np.array(rows)
    (r,) = fit_bands(points, 15, 0, 10)
    assert r["stations"] >= 8 and 0.4 < r["outward_m"] < 0.55
    assert r["bottom_m"] < 5 < r["top_m"]
    points[:, 1] = 0.0
    assert fit_bands(points, 15, 0, 10) == []
