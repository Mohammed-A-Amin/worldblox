"""Render the three sealed native portal meshes with the same orthographic clay camera and light."""

import numpy as np
from construct import OUT, w06
from PIL import Image, ImageDraw
from score import arm, load_asset


def paint(scene, world_base, axes, reg, orientation, bounds):
    width, height = 490, 360
    image = np.full((height, width, 3), [237, 236, 231], np.uint8)
    zbuf = np.full((height, width), -np.inf)
    scale = min(
        (width - 32) / (bounds[2] - bounds[0]), (height - 26) / (bounds[3] - bounds[1])
    )
    mid = (bounds[:2] + bounds[2:]) / 2
    light = np.array([-0.35, 0.51, 0.79])
    light /= np.linalg.norm(light)
    for name in scene.graph.nodes_geometry:
        tf, key = scene.graph[name]
        m = scene.geometry[key].copy()
        m.apply_transform(tf)
        local = (m.triangles + world_base - reg["world_origin"]) @ axes.T
        projected = local @ orientation.T
        for tri, xyz in zip(projected, local):
            px = tri[:, :2].copy()
            px = (px - mid) * [scale, -scale] + [width / 2, height / 2]
            lo = np.maximum(0, np.floor(px.min(0)).astype(int))
            hi = np.minimum([width - 1, height - 1], np.ceil(px.max(0)).astype(int))
            if np.any(lo > hi):
                continue
            yy, xx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
            x = xx + 0.5 - px[0, 0]
            y = yy + 0.5 - px[0, 1]
            e = px[1] - px[0]
            f = px[2] - px[0]
            det = e[0] * f[1] - e[1] * f[0]
            if abs(det) < 1e-9:
                continue
            a = (x * f[1] - y * f[0]) / det
            b = (e[0] * y - e[1] * x) / det
            z = tri[0, 2] + a * (tri[1, 2] - tri[0, 2]) + b * (tri[2, 2] - tri[0, 2])
            depth = zbuf[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
            ok = (a >= 0) & (b >= 0) & (a + b <= 1) & (z >= depth - 1e-8)
            n = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
            n /= max(np.linalg.norm(n), 1e-12)
            if n @ orientation[2] < 0:
                n = -n
            value = (
                184
                if "reveals" in key or key == "stone-front"
                else (95 if "observed-frame" in key else 122)
            )
            color = np.clip(
                value * (0.54 + 0.46 * max(0, n @ light)) * np.array([1.03, 1.0, 0.94]),
                0,
                255,
            )
            depth[ok] = z[ok]
            image[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1][ok] = color
    return Image.fromarray(image)


def main():
    reg = w06.read(w06.HERE / "construction.json")
    axes = np.asarray(reg["world_axes"])
    base = np.asarray(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    front = np.array([-0.42, -0.08, 1])
    front /= np.linalg.norm(front)
    right = np.cross([0, 1, 0], front)
    right /= np.linalg.norm(right)
    up = np.cross(front, right)
    orientation = np.stack([right, up, front])
    worlds = {}
    pts = []
    for mode in ("W12", "A", "B"):
        r, p = arm(mode)
        scene, m = load_asset(r, p, "w06", base, axes, reg)
        pts.append((m.vertices @ orientation.T)[:, :2])
        worlds[mode] = scene
    all_points = np.concatenate(pts)
    bounds = np.r_[all_points.min(0), all_points.max(0)]
    sheet = Image.new("RGB", (1470, 392), (237, 236, 231))
    draw = ImageDraw.Draw(sheet)
    for j, (mode, title) in enumerate(
        [
            ("W12", "70 marks | three images"),
            ("A", "32 marks | one image"),
            ("B", "4 marks + detector | one image"),
        ]
    ):
        sheet.paste(
            paint(worlds[mode], base, axes, reg, orientation, bounds), (j * 490, 0)
        )
        draw.text((j * 490 + 18, 366), title, fill=(42, 42, 40), font_size=16)
    sheet.save(OUT / "portal-budget-clay.png")


if __name__ == "__main__":
    main()
