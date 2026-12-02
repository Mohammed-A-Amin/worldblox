"""Segment sliced construction-view window proposals with the existing pinned SAM 2 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.proposals.read_bytes())
    previous = json.loads(
        Path("worldblox/data/facades/w24024509-segments.json").read_bytes()
    )
    model_id, rev = previous["segmenter"], previous["segmenter_revision"]
    prep = Sam2Processor.from_pretrained(model_id, revision=rev, local_files_only=True)
    model = Sam2Model.from_pretrained(
        model_id, revision=rev, local_files_only=True
    ).eval()
    torch.set_num_threads(2)
    result = {
        "detector": data["model"],
        "detector_revision": data["revision"],
        "segmenter": model_id,
        "segmenter_revision": rev,
        "images": {},
    }
    for name, v in data["views"].items():
        if name not in {"east-a", "east-b"}:
            raise ValueError("Expected the two licensed 2013 construction views")
        p = args.cache / (name + ".jpg")
        if hashlib.sha256(p.read_bytes()).hexdigest() != v["image_digest"]:
            raise ValueError("Source image digest mismatch")
        im = Image.open(p).convert("RGB")
        im.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        if list(im.size) != v["size"]:
            raise ValueError("Detector and segmentation frames differ")
        detections = v["full_and_crops"]
        boxes = [d["box"] for d in detections]
        out = []
        with torch.inference_mode():
            embeds = model.get_image_embeddings(
                prep(images=im, return_tensors="pt").pixel_values
            )
            for i in range(0, len(boxes), 6):
                inputs = prep(
                    images=im, input_boxes=[boxes[i : i + 6]], return_tensors="pt"
                )
                pred = model(
                    image_embeddings=embeds,
                    input_boxes=inputs.input_boxes,
                    multimask_output=False,
                )
                masks = prep.post_process_masks(pred.pred_masks, inputs.original_sizes)[
                    0
                ]
                for j, m in enumerate(masks):
                    contours, _ = cv2.findContours(
                        np.asarray(m.squeeze(), np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    if not contours:
                        continue
                    contour = cv2.approxPolyDP(
                        max(contours, key=cv2.contourArea), 2.0, True
                    ).reshape(-1, 2)
                    if len(contour) >= 3:
                        out.append(
                            {
                                "label": "a window",
                                "score": detections[i + j]["score"],
                                "box": boxes[i + j],
                                "mask": contour.tolist(),
                            }
                        )
        result["images"][name] = {"size": list(im.size), "features": out}
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
