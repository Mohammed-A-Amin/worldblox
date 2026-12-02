"""Estimate count from vertical rise, optionally measuring repeated elevations in the cloud."""
import json
from pathlib import Path
import sys
import numpy as np


def candidates(record):
    length = record["length_m"]
    base = int(np.clip(max(2,length/.36),1,160))
    result = dict(feature=record["feature"],baseline=base,reason="sparse samples")
    pts = np.asarray(record["samples"])
    if len(pts)<12:
        return result
    # Give each occupied station equal influence on coverage and vertical phase.
    bin_index = np.floor(pts[:,0]/.10).astype(int)
    cells = np.array([np.median(pts[bin_index==i],axis=0) for i in np.unique(bin_index)])
    if len(cells)<8:
        return result
    x,z = cells.T
    result["reason"] = "insufficient longitudinal coverage"
    if x[0]>.15*length or x[-1]<.85*length or np.diff(x).max()>.30*length:
        return result
    # Median end strips resist isolated ground returns under landings. Extrapolate
    # only the unmeasured end distance using the slope across the observed span.
    k = max(2,int(len(x)*.10))
    start,end = np.median(z[:k]),np.median(z[-k:])
    rise = abs(end-start)*length/(np.median(x[-k:])-np.median(x[:k]))
    if rise < .14:
        return dict(result, reason="no resolved rise")
    heights = np.arange(.115,.211,.001)
    # Average on the unit circle: a staircase repeats at the same vertical phase
    # even when its horizontal run includes a landing.
    coherence = abs(np.mean(np.exp(2j*np.pi*(z[:,None]-start)/heights),axis=0))
    best = int(np.argmax(coherence))
    measured = heights[best]
    usable = coherence[best]>=.55 and rise/measured>=3
    return dict(result,reason="estimated",rise_m=rise,cells=len(x),
                constant_riser=max(1,round(rise/.165)),
                repeated_riser=max(1,round(rise/(measured if usable else .165))),
                measured_riser_m=measured if usable else None,coherence=coherence[best])


def run(clouds,metadata):
    rows = [candidates(r) for r in clouds]
    labels = {r["feature"]:int(r["mapped_count"]) for r in metadata
              if str(r["mapped_count"]).isdigit()}
    tested = [r for r in rows if r["feature"] in labels and "constant_riser" in r]
    scores = {}
    for subset,group in [("all_tagged", [r for r in rows if r["feature"] in labels]),
                         ("supported", tested),
                         ("repetition_supported",[r for r in tested if r["measured_riser_m"] is not None])]:
        scores[subset] = {}
        for method in ("baseline","constant_riser","repeated_riser"):
            errors = np.array([abs(r.get(method,r["baseline"])-labels[r["feature"]]) for r in group])
            if len(errors):
                scores[subset][method] = dict(sites=len(errors),mae=float(errors.mean()),
                                             exact=int(sum(errors==0)),within_one=int(sum(errors<=1)))
    return dict(summary=scores,rows=rows)


if __name__ == "__main__":
    root = Path(__file__).parent
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_bytes()),json.loads((root/"campus.json").read_bytes())),indent=2))
