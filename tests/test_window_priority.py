import numpy as np
from PIL import Image

from worldblox.window_priority import FEATURES, crop_features, skip_crop


def test_crop_choice_uses_only_full_frame_and_raw_pixels():
    pixels = np.zeros((90, 120), dtype=np.uint8)
    pixels[:35, :40:2] = 255
    image = Image.fromarray(pixels)
    detections = [{"box": [3, 4, 12, 15], "score": 0.8}]
    feat = crop_features(image, detections, image.size)
    assert feat.shape == (4, len(FEATURES)) and np.isfinite(feat).all()
    assert feat[0, FEATURES.index("unique_anchor_count")] > 0
    assert feat[1:, FEATURES.index("unique_anchor_count")].sum() == 0
    # Value a vertical gradient; hashing the filename or consulting another crop would be spurious.
    coef = np.zeros(len(FEATURES))
    coef[FEATURES.index("unique_vertical_change")] = 1
    model = {
        "features": FEATURES,
        "mean": np.zeros(len(coef)),
        "scale": np.ones(len(coef)),
        "coef": coef,
        "offset": 0,
    }
    assert skip_crop(image, detections, image.size, model) == 1
    assert np.isfinite(crop_features(image, [], image.size)).all()
