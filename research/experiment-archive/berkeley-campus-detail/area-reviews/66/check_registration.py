"""Check whether the overlapping Hesse photographs support one north wall plane."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
# Manually traced static corners on the 1200×900 ODAC images. Keep the text
# and opening controls separate from the center bay molding registration.
controls={
    'center surround top left':((291,300),(520,145)),
    'center surround top right':((543,305),(877,63)),
    'center surround bottom left':((278,701),(508,722)),
    'center surround bottom right':((528,704),(872,752)),
}
tests={
    'Hesse first letter upper left':((557,527),(924,454)),
    'Hall last letter lower right':((614,536),(1032,465)),
    'outer transom frame left shoulder':((332,385),(586,269)),
    'outer transom frame right shoulder':((493,388),(806,237)),
    'transom-door horizontal split left':((331,460),(587,374)),
    'transom-door horizontal split right':((489,467),(807,367)),
}


def transfer(matrix, values):
    h=np.column_stack((values,np.ones(len(values))))@matrix.T
    return h[:,:2]/h[:,2,None]


a,b=np.asarray(list(controls.values()),dtype=float).transpose(1,0,2)
x,y=np.asarray(list(tests.values()),dtype=float).transpose(1,0,2)
fit=least_squares(lambda h: (transfer(np.r_[h,1.].reshape(3,3),a)-b).ravel(),
                  np.array([1.3,0,150,0,1.3,-100,0.0,0.0]))
H=np.r_[fit.x,1].reshape(3,3)
predicted=transfer(H,x)
residual=np.linalg.norm(predicted-y,axis=1)
result={'cross_view_map_0372_to_0373':H.tolist(),
        'registration_controls_pixel_pairs':controls,
        'holdouts':{name:{'source_px':pair[0],'observed_px':pair[1],'predicted_px':value.tolist(),
                          'residual_px':float(error)}
                    for (name,pair),value,error in zip(tests.items(),predicted,residual)},
        'holdout_median_px':float(np.median(residual)),
        'holdout_maximum_px':float(residual.max()),
        'metric_opening_fit':'unconfirmed',
        'decision':'The surround transform leaves 19–23 px offsets against the withheld landmarks. Different surface depths, manual picks and camera model may contribute. The height fit alone does not uniquely register a world station.'}
(HERE/'north-photo-registration.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
