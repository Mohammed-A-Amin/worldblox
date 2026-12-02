"""Score fixed finite planar exports against exactly the earlier spatial and visibility tests."""

import numpy as np
import shapely
import trimesh
from PIL import Image, ImageDraw

from build_planes import HERE, OUT, first_premature, observed_rays, transform, w06
from evaluate import areal_support, get_meshes, ray_checks, score


def checked_asset(receipt):
    from pathlib import Path

    p = Path(receipt["path"])
    if w06.digest(p) != receipt["sha256"]:
        raise ValueError("Changed construction GLB")
    return trimesh.load(p, force="scene", process=False).to_geometry()


def continuity(tri, reg):
    area = areal_support(tri, reg)
    shape = shapely.union_all(shapely.polygons(tri[:, :, :2]))
    polys = sorted(
        (p.area for p in shapely.get_parts(shape) if p.area >= 0.1), reverse=True
    )
    return {
        **area,
        "projected_regions_at_least_0.1m2": len(polys),
        "largest_connected_projected_region_m2": polys[0] if polys else 0,
        "largest_three_m2": sum(polys[:3]),
    }


def render(meshes):
    # Draw true triangles in their W06 local coordinates, far to near, with neutral clay and a common camera.
    width, height = 680, 345
    canvas = Image.new("RGB", (2 * width, 2 * height), (246, 246, 245))
    panels = [
        ("native-relief", "W06 sparse"),
        ("guarded-stereo", "W09 guarded stereo"),
        ("planar-before-guard", "W11 planes before ray check"),
        ("planar", "W11 planes after ray check"),
    ]
    for panel, (k, title) in enumerate(panels):
        tri = meshes[k].triangles
        uv = np.stack(
            (tri[:, :, 0] + 0.16 * tri[:, :, 2], -tri[:, :, 1] + 0.055 * tri[:, :, 2]),
            axis=-1,
        )
        x0 = (panel % 2) * width
        y0 = (panel // 2) * height
        pix = uv * 25 + [x0 + 340, y0 + 25]
        depth = tri.mean(1) @ np.array([-0.16, 0.055, 1])
        draw = ImageDraw.Draw(canvas)
        normal = meshes[k].face_normals
        light = np.array([-0.23, 0.42, 1.0])
        light /= np.linalg.norm(light)
        diffuse = 0.66 + 0.34 * abs(normal @ light)
        for i in np.argsort(depth):
            color = tuple((np.array([222, 211, 189]) * diffuse[i]).round().astype(int))
            draw.polygon([tuple(x) for x in pix[i]], fill=color)
        draw.text((x0 + 18, y0 + height - 24), title, fill=(38, 38, 38))
    canvas.save(OUT / "clay-comparison.png")


def main():
    data = w06.read(HERE / "construction.json")
    reg = w06.read(w06.HERE / "construction.json")
    axes, off = transform(reg)
    models = get_meshes(reg)
    del models["stereo-gap"]
    guard = w06.read(HERE.parent / "giannini-depth/guard-construction.json")
    models["guarded-stereo"] = checked_asset(
        {
            "path": "build/giannini-depth/stereo-gap-guarded.glb",
            "sha256": guard["guarded_sha256"],
        }
    )
    for k in ("planar-before-guard", "planar"):
        models[k] = checked_asset(data["assets"][k])
    local = {
        k: trimesh.Trimesh((m.vertices - off) @ axes.T, m.faces, process=False)
        for k, m in models.items()
    }
    rec, ids, xyz, good = w06.load_split()
    take = good & (ids % 5 == 0)
    hold_ids = ids[take]
    hold_q = w06.local_xyz(xyz[take], reg)
    eligible = w06.eligibility(hold_q, reg)
    sites = w06.pool(hold_q[eligible], 0.10)
    if len(sites) != 3102:
        raise ValueError(f"Unexpected held normal-depth sites: {len(sites)}")
    tri = {k: m.triangles for k, m in local.items()}
    grades = score(sites, tri, "planar")
    rays = ray_checks(rec, hold_ids[eligible], hold_q[eligible], local, reg, "planar")
    areas = {k: continuity(t, reg) for k, t in tri.items()}
    o, d, l, n = observed_rays(reg)
    existing, _ = first_premature(local["native-relief"], o, d, l)
    clear = np.ones(len(l), bool)
    clear[existing] = False
    reread, _ = first_premature(local["planar"], o[clear], d[clear], l[clear])
    before, _ = first_premature(
        local["planar-before-guard"], o[clear], d[clear], l[clear]
    )
    fit = w06.read(w06.HERE / "toe-fit.json")
    cam_origin = np.array(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    studio = checked_asset(data["assets"]["planar-studio"])
    expected = (
        (models["planar"].triangles + cam_origin)
        @ np.asarray(fit["world_refit_rotation"])
        * fit["world_refit_scale"]
        + fit["world_refit_translation"]
        - cam_origin
    )
    precision = float(np.abs(expected - studio.triangles).max())
    if precision > 5e-5:
        raise ValueError("Unexpected geographic transform discrepancy")
    render(local)
    result = {
        "protocol": data["protocol"],
        "shape_grade_frame": "W06 original geographic/map-width metric conversion. Held data share source capture and bundle calibration. Studio has independently reported W08 toe transform; these shape grades must not be promoted to absolute world errors.",
        "source_clear_rays_before_guard_obstructed_after_export": len(before),
        "source_clear_rays_after_guard_obstructed_after_export": len(reread),
        "construction_clear_denominator": int(clear.sum()),
        "studio_max_corner_transform_discrepancy_m": precision,
        "areas": areas,
        "held_normal_depth": grades,
        "held_rays": rays,
        "construction_sha256": w06.digest(HERE / "construction.json"),
    }
    w06.write(HERE / "results.json", result)
    for k in models:
        print(k, grades[k], rays["methods"][k], areas[k], flush=True)
    print(
        "new/fixed",
        rays["new_premature_over_25cm"],
        rays["fixed_premature_over_25cm"],
        "source recheck",
        len(reread),
        flush=True,
    )


if __name__ == "__main__":
    main()
