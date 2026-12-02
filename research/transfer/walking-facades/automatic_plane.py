"""Recover wall-aligned metric rectangles from detections and compare to separate manual outlines."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from shapely.geometry import box

from photo_plane import camera, fit


def project(matrix, points):
    pixels = np.c_[points, np.ones(len(points))] @ matrix.T
    return pixels[:, :2] / pixels[:, 2, None]


def corners(bounds):
    l,b,r,t = bounds
    return np.array([[l,b],[r,b],[r,t],[l,t]])


def extent(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


def from_oblique(bounds, projection):
    # Find a wall-aligned rectangle whose four projected corners enclose the
    # observed image box. Simply unprojecting image-box corners widens oblique bays.
    initial = extent(project(np.linalg.inv(projection), corners(bounds)))
    def residual(params):
        return extent(project(projection, corners(params))) - bounds
    solution = least_squares(residual, initial)
    return solution.x


def iou(first, second):
    intersect = first.intersection(second).area
    return intersect / (first.area + second.area - intersect)


def compare(items, labels):
    if not items:
        return dict(proposed=0, matched=0, missed=len(labels), pairs=[])
    overlaps = np.array([[iou(box(*r["bounds"]), box(*l["bounds"])) for l in labels] for r in items])
    # Maximize the number of valid one-to-one matches before breaking ties by IoU.
    rows, cols = linear_sum_assignment(-((overlaps >= .5)*len(items) + overlaps))
    pairs = []
    for i, j in zip(rows,cols):
        if overlaps[i,j] < .5:
            continue
        offsets = (np.array(items[i]["bounds"]) - labels[j]["bounds"]).reshape(2,2).mean(axis=0)
        pairs.append(dict(prediction=int(i), annotation=int(j), iou=float(overlaps[i,j]),
                          center_error_m=float(np.linalg.norm(offsets))))
    return dict(proposed=len(items), matched=len(pairs), missed=len(labels)-len(pairs), pairs=pairs)


def proposals(detections, controls, rect):
    h,_,_,_ = camera(controls)
    west, ceiling, ppm = (rect[k] for k in ("west_m","ceiling_m","ppm"))
    projection = h @ np.array([[-1,0,west],[0,1,-controls["assumed_belt_m"]],[0,0,1]])
    groups = {}
    for name, evidence in detections.items():
        for method in ("boxes","sliced"):
            items = []
            for r in evidence[method]:
                l,t,rt,b = r["box"]
                if name == "davis-photo":
                    bounds = from_oblique(np.array(r["box"]), projection)
                else:
                    bounds = [west-rt/ppm, ceiling-b/ppm, west-l/ppm, ceiling-t/ppm]
                x0,y0,x1,y1 = bounds
                if 0 <= x0 < x1 <= west and y1 > y0:
                    items.append(dict(bounds=list(bounds), score=r["score"], crop=r["crop"]))
            groups[name+"-"+method] = items
    return groups


if __name__ == "__main__":
    directory = Path(__file__).parent
    controls = json.loads((directory/"davis-photo-controls.json").read_bytes())
    detections = json.loads((directory/"davis-auto-detections.json").read_bytes())["images"]
    rect = json.loads(Path("build/bancroft-house-evidence/davis-rectified.json").read_bytes())
    groups = proposals(detections, controls, rect)
    labels = [w for w in fit(controls)["inferred_openings"] if w["bounds"][0]>=0]
    results = {k: dict(grade=compare(v,labels), proposals=v) for k,v in groups.items()}
    print(json.dumps(results, indent=2))
