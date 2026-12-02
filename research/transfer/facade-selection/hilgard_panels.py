"""One source-level discriminative veto against confusing facades with real ornamental stone."""

import argparse
import json
import sys
from pathlib import Path
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1] / "berkeley/automatic-openings"
sys.path.insert(0, str(AUDIT))
from detect import MODEL, REV, read_views, detect, nms

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, revision=REV, local_files_only=True
    ).eval()
    rows = {}
    for name, digest, im in read_views(
        [f"hilgard-{n}" for n in (3, 4, 15, 16, 17, 18, 20)], None
    ):
        w, h = im.size
        windows = nms(detect(im, proc, model, (0, 0, w, h), (w, h), 0))
        inputs = proc(
            images=im,
            text="a decorative stone panel. a stone relief. a mural.",
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = model(**inputs)
        result = proc.post_process_grounded_object_detection(
            output,
            inputs.input_ids,
            threshold=0.20,
            text_threshold=0.20,
            target_sizes=[(h, w)],
        )[0]
        negatives = [
            {
                "box": [round(v, 3) for v in b.tolist()],
                "score": round(float(s), 5),
                "label": l,
            }
            for b, s, l in zip(result["boxes"], result["scores"], result["text_labels"])
            if any(
                w in l.lower()
                for w in ("decorative", "stone", "relief", "mural", "panel")
            )
        ]
        statuses = []
        for det in windows:
            x, y, X, Y = det["box"]
            area = (X - x) * (Y - y)
            veto = []
            for j, m in enumerate(negatives):
                l, t, r, b = m["box"]
                common = max(0, min(r, X) - max(l, x)) * max(0, min(b, Y) - max(t, y))
                if (
                    common >= 0.70 * area
                    and (r - l) * (b - t) <= 3 * area
                    and m["score"] >= det["score"] + 0.02
                ):
                    veto.append(j)
            statuses.append({**det, "veto_ids": veto})
        rows[name] = {
            "image_sha1": digest,
            "size": [w, h],
            "window_candidates": statuses,
            "negative_candidates": negatives,
        }
        print(
            name, len(statuses), sum(bool(r["veto_ids"]) for r in statuses), flush=True
        )
    a.output.write_text(json.dumps(rows, sort_keys=True, indent=1) + "\n")
