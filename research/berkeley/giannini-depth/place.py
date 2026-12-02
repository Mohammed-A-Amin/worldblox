"""Transport the sealed W09 geometry through the already fitted W06 map similarity."""

import numpy as np
import trimesh
from construct import HERE, OUT, w06


def main(guarded=False):
    base_name = "stereo-gap-guarded" if guarded else "stereo-gap"
    seal = w06.read(
        HERE / ("guard-construction.json" if guarded else "construction.json")
    )
    src = OUT / (base_name + ".glb")
    if w06.digest(src) != seal["guarded_sha256" if guarded else "output_sha256"]:
        raise ValueError("Changed stereo GLB")
    geo_file = w06.HERE / "geographic-fit.json"
    geo = w06.read(geo_file)
    r = np.array(geo["world_refit_rotation"])
    t = np.array(geo["world_refit_translation"])
    s = geo["world_refit_scale"]
    origin = np.asarray(
        w06.read(w06.CAMPUS / "manifest.json")["assembled_origin_east_up_south_m"]
    )
    scene = trimesh.load(src, force="scene")
    for mesh in scene.geometry.values():
        mesh.vertices = s * (mesh.vertices + origin) @ r + t - origin
    dst = OUT / (base_name + "-anchored.glb")
    scene.export(dst)
    reopened = trimesh.load(dst, force="scene")
    old = w06.ROOT / "native-relief-anchored.glb"
    if w06.digest(old) != geo["exports"]["native-relief"]:
        raise ValueError("Changed W06 anchored GLB")
    baseline = trimesh.load(old, force="scene").to_geometry()
    np.testing.assert_array_equal(
        reopened.geometry["w06-sparse"].vertices, baseline.vertices
    )
    np.testing.assert_array_equal(reopened.geometry["w06-sparse"].faces, baseline.faces)
    for name, m in reopened.geometry.items():
        np.testing.assert_allclose(
            m.vertices, scene.geometry[name].vertices, atol=2e-5, rtol=0
        )
    w06.write(
        HERE / ("guard-placement.json" if guarded else "placement.json"),
        {
            "relative_sha256": w06.digest(src),
            "geographic_fit_sha256": w06.digest(geo_file),
            "anchored_sha256": w06.digest(dst),
            "anchored_sparse_sha256": w06.digest(old),
            "vertices_equal_to_prior_anchored_sparse": True,
            "geographic_refit_scale": s,
            "use": "local research only; no source pixel distribution; geographic attachment requires independent checks",
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guarded", action="store_true")
    main(parser.parse_args().guarded)
