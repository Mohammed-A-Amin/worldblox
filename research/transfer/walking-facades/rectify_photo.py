"""Warp a registered street image onto its facade plane before detecting windows."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from photo_plane import camera


def warp(photo, controls, west, ppm=48):
    matrix, _, _, _ = camera(controls)
    size = tuple(controls["size_px"])
    if size != (photo.shape[1], photo.shape[0]):
        raise ValueError("Camera controls and photo dimensions differ")
    # Include one metre above the eave and continue one storey below the belt.
    ceiling = controls["assumed_eave_m"] + 1
    bottom = controls["assumed_belt_m"] - 5
    transform = np.array([[ppm,0,0],[0,-ppm,(ceiling-controls["assumed_belt_m"])*ppm],[0,0,1]]) @ np.linalg.inv(matrix)
    result = cv2.warpPerspective(photo, transform, (round(west*ppm), round((ceiling-bottom)*ppm)),
                                 borderValue=(128,128,128))
    return result, dict(transform=transform.tolist(), west_m=west, ceiling_m=ceiling, ppm=ppm)


if __name__ == "__main__":
    image, controls, output = map(Path, sys.argv[1:])
    result, meta = warp(cv2.imread(str(image)), json.loads(controls.read_bytes()), 20.6884658777)
    cv2.imwrite(str(output), result)
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
