"""Produce pixel observations for subsequent registration. Run in the optional vision env."""

import argparse
import json
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import torch
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    Sam2Model,
    Sam2Processor,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    # CPU makes the small offline landmark job reproducible across machines with different GPUs.
    detector_id = "IDEA-Research/grounding-dino-tiny"
    segmenter_id = "facebook/sam2.1-hiera-tiny"
    detector_revision = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
    segmenter_revision = "de431c4043854a71d8101e17995dfe596bf101a5"
    detector_prep = AutoProcessor.from_pretrained(
        detector_id, revision=detector_revision
    )
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(
        detector_id, revision=detector_revision
    ).eval()
    sam_prep = Sam2Processor.from_pretrained(segmenter_id, revision=segmenter_revision)
    sam = Sam2Model.from_pretrained(segmenter_id, revision=segmenter_revision).eval()
    result = {
        "detector": detector_id,
        "detector_revision": detector.config._commit_hash,
        "segmenter": segmenter_id,
        "segmenter_revision": sam.config._commit_hash,
        "images": {},
    }
    for path in args.images:
        image = Image.open(path).convert("RGB")
        image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        text = "a window. a door."
        data = detector_prep(images=image, text=text, return_tensors="pt")
        with torch.inference_mode():
            pred = detector(**data)
        det = detector_prep.post_process_grounded_object_detection(
            pred,
            data.input_ids,
            threshold=0.24,
            text_threshold=0.20,
            target_sizes=[(image.height, image.width)],
        )[0]
        boxes = det["boxes"].cpu().numpy()
        names = det.get("text_labels", det["labels"])
        features = []
        if len(boxes):
            with torch.inference_mode():
                embed = sam.get_image_embeddings(
                    sam_prep(images=image, return_tensors="pt").pixel_values
                )
                for i in range(0, len(boxes), 6):
                    inputs = sam_prep(
                        images=image,
                        input_boxes=[boxes[i : i + 6].tolist()],
                        return_tensors="pt",
                    )
                    pred = sam(
                        image_embeddings=embed,
                        input_boxes=inputs.input_boxes,
                        multimask_output=False,
                    )
                    masks = sam_prep.post_process_masks(
                        pred.pred_masks, inputs.original_sizes
                    )[0]
                    for j, mask in enumerate(masks):
                        idx = i + j
                        contours, _ = cv2.findContours(
                            np.asarray(mask.squeeze(), np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        if not contours:
                            continue
                        cnt = max(contours, key=cv2.contourArea)
                        edge = cv2.approxPolyDP(cnt, 2.0, True).reshape(-1, 2)
                        if len(edge) >= 3:
                            features.append(
                                {
                                    "label": str(names[idx]),
                                    "score": round(float(det["scores"][idx]), 4),
                                    "box": np.round(boxes[idx], 1).tolist(),
                                    "mask": edge.tolist(),
                                }
                            )
        result["images"][path.stem] = {"size": image.size, "features": features}
        print(path.stem, len(features), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
