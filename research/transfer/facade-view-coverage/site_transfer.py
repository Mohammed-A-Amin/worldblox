"""Seal the layout solver's independent-site candidates, and grade them only after annotation."""

import argparse
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eth3d-facade"))
from scene import HERE as SITE
from scene import IMAGES, SOURCE, bind_geometry

fit, sweep = bind_geometry()
import layout
from experiment import OUT, read, write_json
from PIL import Image


def load_packet(key):
    boxes = read(SITE / (key + "-construction.json"))
    base = read(SITE / (key + "-selective.json"))
    names = base["construction_views"]
    split = read(SITE / (key + "-split.json"))
    if (
        names != split["construction"]
        or split["evaluation_image"] in boxes
        or set(boxes) != set(names)
    ):
        raise ValueError("Construction camera mismatch")
    cams = fit.cameras(names, {k: boxes[k]["size"] for k in names})
    points, _ = fit.ties(names, cams, boxes)
    photos = {}
    for k in names:
        img = Image.open(IMAGES / k).convert("L")
        img.thumbnail(boxes[k]["size"], Image.Resampling.LANCZOS)
        photos[k] = layout.np.asarray(img)
    options = layout.select_planes(names, cams, boxes, points, photos)
    return base, names, cams, boxes, options


def seal():
    out = {}
    for group in ("a", "b"):
        inputs = load_packet(group)
        for key, gate in (("geometry", False), ("texture", True)):
            g = layout.augment(*inputs, gate)
            file = OUT / ("facade-" + group + "-" + key + ".glb")
            fit.write_mesh(g, file)
            write_json(file.with_suffix(".json"), g)
            label = group + "-" + key
            out[label] = {
                "source": str(SITE.name),
                "count": len(g["openings"]),
                "mesh_sha256": g.get("mesh_sha256"),
                "record_sha256": sha256(
                    file.with_suffix(".json").read_bytes()
                ).hexdigest(),
                "source_split_sha256": sha256(
                    (SITE / (group + "-split.json")).read_bytes()
                ).hexdigest(),
            }
    write_json(HERE / "site-seal.json", out)


def grade_site():
    import grade

    grade.DATA = SOURCE
    out = {}
    for label, record in read(HERE / "site-seal.json").items():
        group = label.split("-")[0]
        path = OUT / ("facade-" + label + ".glb")
        if (
            sha256(path.with_suffix(".json").read_bytes()).hexdigest()
            != record["record_sha256"]
        ):
            raise ValueError("Changed frozen geometry")
        labels = SITE / (group + "-labels.json")
        data = read(labels)
        if (
            data["image"] != read(SITE / (group + "-split.json"))["evaluation_image"]
            or data["source_sha256"]
            != sha256((IMAGES / data["image"]).read_bytes()).hexdigest()
        ):
            raise ValueError("Invalid holdout labels")
        g = read(path.with_suffix(".json"))
        if g["openings"]:
            result = grade.grade(g, path, labels)
        else:
            result = {
                "exported_quads": 0,
                "heldout_matched_boxes_at_iou_0_5": 0,
                "heldout_reference_boxes": len(data["boxes"]),
                "unmatched_visible_projected_quads": 0,
                "unmatched_reference_boxes": len(data["boxes"]),
                "projections_outside_annotated_region": 0,
                "solid_control_hits": 0,
                "solid_control_total": len(data["solid_probes"]),
                "entries": [],
            }
        out[label] = result
    write_json(HERE / "site-grades.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("seal", "grade"))
    if p.parse_args().stage == "seal":
        seal()
    else:
        grade_site()
