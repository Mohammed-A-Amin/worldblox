"""Multi-camera source-only geometry of a physical stair with calibrated fisheye rays."""

import json
import struct
from hashlib import file_digest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
DATA = Path("build/giannini-views/colmap/sparse/0")
OUT = Path("build/giannini-stair-check")
HOLD = 225


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


class Cameras:
    def __init__(self):
        n, cid, kind, w, h, *params = struct.unpack(
            "<QiiQQ8d", (DATA / "cameras.bin").read_bytes()
        )
        if (n, kind, w, h) != (1, 5, 3008, 2000):
            raise ValueError("Changed OPENCV_FISHEYE calibration")
        fx, fy, cx, cy, *d = params
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        self.d = np.array(d)
        data = (DATA / "images.bin").read_bytes()
        self.R = {}
        self.C = {}
        pos = 8
        for _ in range(struct.unpack_from("<Q", data)[0]):
            _, qw, qx, qy, qz, tx, ty, tz, ic = struct.unpack_from("<i7di", data, pos)
            pos += 64
            if ic != cid:
                raise ValueError("Changed camera")
            end = data.index(b"\0", pos)
            f = int(Path(data[pos:end].decode()).stem.split("_")[-1])
            pos = end + 1
            nobs = struct.unpack_from("<Q", data, pos)[0]
            pos += 8 + nobs * 24
            R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            self.R[f] = R
            self.C[f] = -R.T @ np.array([tx, ty, tz])
        if pos != len(data):
            raise ValueError("Invalid COLMAP images")

    def ray(self, frame, p):
        uv = cv2.fisheye.undistortPoints(
            np.asarray(p, dtype=float).reshape(1, 1, 2), self.K, self.d
        ).ravel()
        r = np.r_[uv, 1.0] @ self.R[frame]
        return r / np.linalg.norm(r)

    def project(self, frame, xyz):
        c = (np.asarray(xyz) - self.C[frame]) @ self.R[frame].T
        shape = c.shape[:-1]
        uv, _ = cv2.fisheye.projectPoints(
            c.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.d
        )
        return uv.reshape((*shape, 2))

    def triangulate(self, clicks):
        frames = list(clicks)
        directions = np.array([self.ray(f, clicks[f]) for f in frames])
        normals = np.eye(3) - directions[:, :, None] * directions[:, None, :]
        camera = np.array([self.C[f] for f in frames])
        return np.linalg.solve(normals.sum(0), np.einsum("ijk,ik->j", normals, camera))


SPANS = {
    "lowest_full_lateral_outer_bends": ("low_left_outer", "low_right_outer"),
    "lowest_straight_frontal_run": ("low_left_front", "low_right_front"),
    "lowest_left_wing_endpoint_chord": ("low_left_outer", "low_left_front"),
    "lowest_right_wing_endpoint_chord": ("low_right_front", "low_right_outer"),
    "upper_front_strip": ("upper_left_front", "upper_right_front"),
    "upper_outer_strip": ("upper_left_outer", "upper_right_outer"),
    "left_side_return_to_rear_contact": ("low_left_outer", "rear_left"),
    "whole_jamb_opening_including_sidelights": ("jamb_left", "jamb_right"),
}


def run():
    camera = Cameras()
    labels = json.loads((HERE / "labels.json").read_bytes())
    held = {}
    for fname in ["heldout.json", "heldout-upper.json", "heldout-rear.json"]:
        if (HERE / fname).exists():
            packet = json.loads((HERE / fname).read_bytes())
            held.update(
                {
                    k: (packet.get("frame", 0) or packet["frames"][k], p)
                    for k, p in packet["pixels_full"].items()
                }
            )
    points = {}
    draws = {}
    omits = {}
    info = {}
    noise = np.random.default_rng(20261201)
    for key, rows in labels.items():
        obs = {int(f): p for f, p in rows.items()}
        val_frame, other = held[key]
        if val_frame in obs or HOLD in obs:
            raise ValueError("Validation view leaked")
        x = camera.triangulate(obs)
        points[key] = x
        rays = np.array([camera.ray(f, p) for f, p in obs.items()])
        ang = np.degrees(np.arccos(np.clip(rays @ rays.T, -1, 1)))
        omits[key] = {
            f: camera.triangulate({n: v for n, v in obs.items() if n != f}) for f in obs
        }
        draws[key] = np.array(
            [
                camera.triangulate(
                    {f: p + noise.normal(0, 3, 2) for f, p in obs.items()}
                )
                for _ in range(700)
            ]
        )
        info[key] = {
            "xyz_colmap": x.tolist(),
            "fit_full_px": {
                f: float(np.linalg.norm(camera.project(f, x) - v))
                for f, v in obs.items()
            },
            "heldout_frame": val_frame,
            "heldout_full_px": float(
                np.linalg.norm(camera.project(val_frame, x) - other)
            ),
            "max_ray_angle_deg": float(ang.max()),
            "leave_one_view_max_displacement": max(
                float(np.linalg.norm(o - x)) for o in omits[key].values()
            ),
        }
    distances = {}
    for key, (a, b) in SPANS.items():
        if a not in points or b not in points:
            continue
        nom = float(np.linalg.norm(points[a] - points[b]))
        dd = np.linalg.norm(draws[a] - draws[b], axis=1)
        v = [
            np.linalg.norm(omits[a].get(f, points[a]) - omits[b].get(f, points[b]))
            for f in set(omits[a]) | set(omits[b])
        ]
        distances[key] = {
            "point_pair": [a, b],
            "length_colmap": nom,
            "independent_3px_click_noise_95pct_interval": np.quantile(
                dd, [0.025, 0.975]
            ).tolist(),
            "one_fit_camera_removed_length_range": [float(min(v)), float(max(v))],
        }
    inputs = {f: digest(DATA / f) for f in ("cameras.bin", "images.bin")}
    frames = {int(n) for row in labels.values() for n in row} | {
        v[0] for v in held.values()
    }
    hashes = {}
    for f in sorted(frames):
        name = f"frame_{f:05d}.jpeg"
        src = next(
            (
                p / name
                for p in (
                    Path("build/giannini-views/images"),
                    OUT / "full",
                    Path("build/giannini-views/images_2"),
                    OUT,
                )
                if (p / name).is_file()
            ),
            None,
        )
        if src is None:
            raise FileNotFoundError(name)
        hashes[name] = {"sha256": digest(src), "location": str(src)}
    info["rear_right"]["interpretation"] = (
        "Ambiguous where the widest tread ends beside the rail; multi-view and reserved-view errors preclude a rear-tip-to-rear-tip width."
    )
    report = {
        "coordinate_system": "Original calibrated COLMAP coordinates; no supplied or fitted metric scale applied.",
        "source_cameras": inputs,
        "source_frames": hashes,
        "labels_sha256": digest(HERE / "labels.json"),
        "points": info,
        "spans": distances,
    }
    (HERE / "results.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    for k, v in distances.items():
        print(
            k, v["length_colmap"], v["one_fit_camera_removed_length_range"], flush=True
        )


if __name__ == "__main__":
    run()
