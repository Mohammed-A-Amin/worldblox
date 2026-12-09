"""Replay manually traced Physics South ground-photo components in local face coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def box(left, top, right, bottom):
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


WEST = {
    "name": "West entry",
    "key": "west-entry",
    "photo": "physics-ground-1.jpg",
    "sha1": "51a5e8457317145c7b8d05d181b1f3ad7ad6d85b",
    "controls": [(300, 143), (569, 142), (577, 645), (292, 645)],
    "components": {
        "left leaf": [(300, 143), (434, 143), (435, 645), (292, 645)],
        "right leaf": [(434, 143), (569, 142), (577, 645), (435, 645)],
        "left upper molding": box(318, 160, 415, 259),
        "right upper molding": box(453, 159, 552, 259),
        "left middle molding": box(316, 275, 416, 477),
        "right middle molding": box(453, 275, 554, 477),
        "left lower molding": box(313, 491, 415, 597),
        "right lower molding": box(453, 491, 556, 597),
    },
}


def east_bay(name, controls, component_boxes):
    labels = [
        "upper left sash", "upper right sash", "lower left sash", "lower right sash",
        "upper sill band", "lower sill band",
    ]
    return {
        "name": name,
        "key": name.lower().replace(" ", "-"),
        "photo": "physics-ground-0.jpg",
        "sha1": "375716c1b98a521fbeda59b23364fc2ab61f1dc2",
        "controls": controls,
        "components": dict(zip(labels, [box(*bounds) for bounds in component_boxes], strict=True)),
    }


# Each short patch has its own control points. The wide photo shows a bowed cornice,
# so a single planar warp across the entire frontage would move bay positions.
EAST = [
    east_bay("East bay A", [(466, 97), (533, 96), (533, 267), (463, 269)], [
        (475, 102, 501, 162), (506, 101, 530, 160),
        (473, 199, 500, 262), (506, 198, 530, 261),
        (470, 162, 530, 168), (469, 262, 531, 267),
    ]),
    east_bay("East bay B", [(557, 94), (625, 93), (629, 266), (558, 267)], [
        (563, 100, 587, 158), (599, 99, 623, 158),
        (563, 196, 591, 259), (598, 196, 625, 258),
        (561, 159, 624, 165), (560, 259, 627, 264),
    ]),
    east_bay("East bay C", [(656, 92), (724, 92), (727, 265), (657, 266)], [
        (660, 98, 682, 155), (694, 98, 720, 156),
        (661, 193, 686, 258), (694, 193, 722, 258),
        (658, 157, 723, 163), (659, 258, 725, 264),
    ]),
]

UNIT_FACE = np.asarray(box(0, 0, 1, 1), dtype=float)


def homography(source, target):
    equations, values = [], []
    for (x, y), (u, v) in zip(source, target, strict=True):
        equations.extend([(x, y, 1, 0, 0, 0, -x * u, -y * u), (0, 0, 0, x, y, 1, -x * v, -y * v)])
        values.extend((u, v))
    return np.append(np.linalg.solve(equations, values), 1).reshape(3, 3)


def project(homography_matrix, points):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ homography_matrix.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def rectify(path, trace, output):
    if hashlib.sha1(path.read_bytes()).hexdigest() != trace["sha1"]:
        raise ValueError(f"Photo pixels do not match the traced source: {path}")
    source = Image.open(path).convert("RGB")
    controls = np.asarray(trace["controls"], dtype=float)
    pixel_to_face = homography(controls, UNIT_FACE)
    polygons = {
        name: project(pixel_to_face, pixels)
        for name, pixels in trace["components"].items()
    }
    if not np.allclose(project(pixel_to_face, controls), UNIT_FACE):
        raise ValueError(f"The rectification failed its control check: {trace['name']}")
    if any(np.any((vertices < -0.025) | (vertices > 1.025)) for vertices in polygons.values()):
        raise ValueError(f"A traced component leaves its face patch: {trace['name']}")

    # The output aspect ratio only approximates the apparent source ratio. Each
    # recorded axis is normalized independently for use with surveyed dimensions.
    width = 280
    height = round(width * np.linalg.norm(controls[3] - controls[0]) / np.linalg.norm(controls[1] - controls[0]))
    output_to_source = homography(box(0, 0, width, height), controls)
    corrected = source.transform(
        (width, height), Image.Transform.PERSPECTIVE, output_to_source.ravel()[:-1],
        resample=Image.Resampling.BICUBIC,
    )
    drawing = ImageDraw.Draw(corrected)
    for name, vertices in polygons.items():
        color = "#53e2fd" if "leaf" in name or "sash" in name else "#ffa044"
        drawing.polygon([tuple(point) for point in vertices * [width, height]], outline=color, width=2)
    corrected.save(output / f"{trace['key']}.png")
    return {
        "face_patch": trace["name"],
        "source_image": path.name,
        "source_sha1": trace["sha1"],
        "control_pixels_tl_tr_br_bl": trace["controls"],
        "component_pixels_tl_tr_br_bl": trace["components"],
        "component_face_uv": {name: vertices.round(5).tolist() for name, vertices in polygons.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo_dir", type=Path, help="Directory with both traced JPEGs and photo-sources.json")
    args = parser.parse_args()
    sources = json.loads((args.photo_dir / "photo-sources.json").read_text())
    traces = [WEST, *EAST]
    patches = [rectify(args.photo_dir / trace["photo"], trace, args.photo_dir) for trace in traces]
    receipt = {
        "building": "Physics South (historic LeConte Hall)",
        "map_feature": "w874446648",
        "building_identity": "https://physics.berkeley.edu/news-events/news/leconte-barrows-halls-lose-their-names",
        "coordinates": "Local face fractions, x right and y down. Absolute width and height are unverified.",
        "method": "Manual image-space traces projected by a four-point homography per patch.",
        "limitations": [
            "Source captures date to 2009 and 2011. Current surroundings and door details are unconfirmed.",
            "The west door and the east sashes are opposite faces with independent control patches.",
            "The trace records visible planar outlines. Sill and door molding projection, material and depth need independent evidence.",
            "The western door has no mapped threshold or opening dimensions. No campus mesh was replaced.",
        ],
        "sources": sources,
        "patches": patches,
    }
    (args.photo_dir / "ground-photo-facade-traces.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
