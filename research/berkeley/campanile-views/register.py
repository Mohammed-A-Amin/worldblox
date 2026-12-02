"""Fit a metric camera-rig similarity to nearby ground controls and audit two held-out tower heights."""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from worldblox.grid import Grid
from worldblox.survey import HALO, _fingerprint

HERE = Path(__file__).resolve().parent
OUT = Path("build/campanile-views")
NAIP = (
    Path(".cache/worldblox/survey/raw/naip-2022")
    / _fingerprint(Grid())
    / "rgba-nir.tif"
)
SURVEYS = Path(".cache/worldblox/survey/derived") / _fingerprint(Grid())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cameras():
    count, cid, model, w, h, fx, fy, cx, cy = struct.unpack(
        "<QiiQQ4d", (OUT / "intrinsics").read_bytes()
    )
    if (count, model) != (1, 1):
        raise ValueError("Expect one PINHOLE camera")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    data = (OUT / "images.bin").read_bytes()
    n = struct.unpack_from("<Q", data)[0]
    records = {}
    pos = 8
    for _ in range(n):
        _id, *v = struct.unpack_from("<i7di", data, pos)
        pos += 64
        if v[-1] != cid:
            raise ValueError("Unexpected intrinsics")
        end = data.index(b"\0", pos)
        name = data[pos:end].decode()
        pos = end + 1
        npts = struct.unpack_from("<Q", data, pos)[0]
        pos += 8 + 24 * npts
        R = Rotation.from_quat([*v[1:4], v[0]]).as_matrix()
        records[int(Path(name).stem)] = K @ np.column_stack([R, v[4:7]])
    if pos != len(data):
        raise ValueError("Unconsumed camera bytes")
    return records, (w, h)


def tri(obs, ids, cams):
    system = []
    for i in ids:
        u, v = obs[i]
        P = cams[i]
        system.extend([u * P[2] - P[0], v * P[2] - P[1]])
    X = np.linalg.svd(system)[2][-1]
    return X[:3] / X[3]


def observations(row, wh):
    obs = {}
    for key, v in row["image"].items():
        i = int(key)
        if len(v) == 2:
            obs[i] = np.asarray(v) * np.array(wh) / [1200, 674]
        else:
            obs[i] = np.array(v[:2])
    return obs


def image_errors(xyz, obs, cams):
    out = {}
    for i, p in obs.items():
        uvz = cams[i] @ np.r_[xyz, 1]
        if uvz[2] <= 0:
            raise ValueError("Control behind camera")
        out[i] = float(np.linalg.norm(p - uvz[:2] / uvz[2]))
    return out


def similarity(local, world):
    a = local - local.mean(0)
    b = world - world.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.ones(3)
    sign[-1] = np.sign(np.linalg.det(u @ vt))
    R = (u * sign) @ vt
    k = np.dot(s, sign) / np.sum(a * a)
    t = world.mean(0) - k * local.mean(0) @ R
    return k, R, t


def ground_source(uv):
    px = np.array([1268, 542]) + (np.array(uv) + 0.5) / 3
    with Image.open(NAIP) as im:
        t = im.tag_v2[33922]
        s = im.tag_v2[33550]
    x, z = Grid().project(t[3] + px[0] * s[0], t[4] - px[1] * s[1])
    with np.load(SURVEYS / "CA_AlamedaCo_3_2021/raster.npz") as ras:
        ix, iz = np.floor([x + HALO, z + HALO]).astype(int)
        ground = ras["ground"][iz - 2 : iz + 3, ix - 2 : ix + 3]
    return [float(x), float(-z), float(np.nanmedian(ground))]


def fit():
    cams, wh = cameras()
    labels = json.loads((HERE / "labels.json").read_bytes())
    local = []
    world = []
    rows = {}
    for name, row in labels["ground"].items():
        obs = observations(row, wh)
        x = tri(obs, obs, cams)
        y = ground_source(row["naip"])
        rows[name] = {
            "reprojection_px": image_errors(x, obs, cams),
            "local": x.tolist(),
            "survey": y,
        }
        local.append(x)
        world.append(y)
    local = np.array(local)
    world = np.array(world)
    k, R, t = similarity(local, world)
    for i, (name, row) in enumerate(rows.items()):
        row["ground_residual_xyz_m"] = (k * local[i] @ R + t - world[i]).tolist()
        good = np.arange(len(rows)) != i
        lk, lr, lt = similarity(local[good], world[good])
        row["leave_one_out_error_m"] = float(
            np.linalg.norm(lk * local[i] @ lr + lt - world[i])
        )
    targets = {}
    for name, row in labels["tower"].items():
        obs = observations(row, wh)
        used = row["fit"]
        x = tri(obs, used, cams)
        targets[name] = {
            "fit_frames": used,
            "reprojection_px": image_errors(x, obs, cams),
            "world_east_north_navd88_m": (k * x @ R + t).tolist(),
        }
    return {
        "cameras": len(cams),
        "scale_m_per_local_unit": float(k),
        "rotation_row_major": R.tolist(),
        "translation_m": t.tolist(),
        "ground": rows,
        "tower": targets,
        "labels_sha256": sha(HERE / "labels.json"),
        "protocol_sha256": sha(HERE / "protocol.md"),
        "source_sha256": {
            n: sha(OUT / n)
            for n in ("intrinsics", "images.bin", "poses", "points", "panorama")
        },
        "naip_sha256": sha(NAIP),
        "primary_ground_raster_sha256": sha(SURVEYS / "CA_AlamedaCo_3_2021/raster.npz"),
    }


def run_fit():
    j = fit()
    (HERE / "fit.json").write_text(json.dumps(j, indent=2, sort_keys=True) + "\n")
    for key, r in j["ground"].items():
        print(
            key,
            r["reprojection_px"],
            r["leave_one_out_error_m"],
            r["ground_residual_xyz_m"],
        )
    for key, r in j["tower"].items():
        print(key, r)


if __name__ == "__main__":
    run_fit()
