"""Run and seal both frozen methods for the specified camera partitions."""

import argparse
import json
import sys
import time

from scene import BUILD, HERE, IMAGES, UPSTREAM, bind_geometry, sha, write


def detect_groups():
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    sys.path.insert(0, str(UPSTREAM))
    from detect_views import MODEL, REV, detect, nms

    torch.set_num_threads(2)
    prep = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, revision=REV, local_files_only=True
    ).eval()
    for group in ("a", "b"):
        split = json.loads((HERE / f"{group}-split.json").read_bytes())
        out, times = {}, {}
        for name in split["construction"]:
            path = IMAGES / name
            image = Image.open(path).convert("RGB")
            image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
            w, h = image.size
            start = time.perf_counter()
            preds = nms(detect(image, prep, model, (0, 0, w, h), (w, h), 0))
            times[name] = time.perf_counter() - start
            out[name] = {"windows": preds, "sha256": sha(path), "size": [w, h]}
            print(group, name, len(preds), flush=True)
        write(HERE / f"{group}-construction.json", out)
        write(HERE / f"{group}-detection-time.json", times)


def reconstruct_groups():
    import cv2

    cv2.setNumThreads(2)
    fit, sweep = bind_geometry()
    frozen, elapsed = {}, {}
    for group in ("a", "b"):
        split = HERE / f"{group}-split.json"
        boxes = HERE / f"{group}-construction.json"
        obs = json.loads(boxes.read_bytes())
        for method in ("sparse", "selective"):
            start = time.perf_counter()
            artifact = HERE / f"{group}-{method}.json"
            glb = BUILD / f"{group}-{method}.glb"
            result = (
                fit.fit(obs, split)
                if method == "sparse"
                else sweep.reconstruct(obs, method, split)
            )
            fit.write_mesh(result, glb)
            result["split_sha256"] = sha(split)
            result["boxes_sha256"] = sha(boxes)
            elapsed[artifact.name] = time.perf_counter() - start
            result["method"] = method
            write(artifact, result)
            frozen[artifact.name] = sha(artifact)
            print(
                group,
                method,
                len(result["openings"]),
                round(elapsed[artifact.name], 2),
                flush=True,
            )
    write(HERE / "sealed-geometries.json", frozen)
    write(HERE / "construction-time.json", elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("detect", "fit"))
    if parser.parse_args().stage == "detect":
        detect_groups()
    else:
        reconstruct_groups()
