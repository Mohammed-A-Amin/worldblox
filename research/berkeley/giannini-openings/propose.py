"""Run the pinned full-view detector on construction pixels only, retaining unambiguous door and window classes."""

import sys
from time import perf_counter

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from views import HERE, TRAIN, file, read, write

sys.path.insert(0, str(HERE.parent / "automatic-openings"))
from detect import MODEL, PROMPT, REV, nms


def main():
    torch.set_num_threads(2)
    prep = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, revision=REV, local_files_only=True
    ).eval()
    result = {}
    supplement = "--supplement" in sys.argv
    selected = [r["i"] for r in read("supplement.json")] if supplement else TRAIN
    for i in selected:
        start = perf_counter()
        im = Image.open(file(i)).convert("RGB")
        im.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        data = prep(images=im, text=PROMPT, return_tensors="pt")
        with torch.inference_mode():
            pred = model(**data)
        det = prep.post_process_grounded_object_detection(
            pred,
            data.input_ids,
            threshold=0.24,
            text_threshold=0.20,
            target_sizes=[(im.height, im.width)],
        )[0]
        items = {"window": [], "door": []}
        for label, score, box in zip(det["text_labels"], det["scores"], det["boxes"]):
            classes = [k for k in items if k in str(label).lower()]
            if len(classes) != 1:
                continue
            k = classes[0]
            items[k].append(
                {
                    "kind": k,
                    "score": round(float(score), 5),
                    "box": [round(x, 3) for x in box.tolist()],
                    "crop": 0,
                }
            )
        boxes = [r for kind in items for r in nms(items[kind])]
        result[i] = {"size": im.size, "boxes": boxes, "seconds": perf_counter() - start}
        print(i, [(k, len(items[k])) for k in items], len(boxes), flush=True)
    write(
        "supplement-proposals.json" if supplement else "construction-proposals.json",
        result,
    )


if __name__ == "__main__":
    main()
