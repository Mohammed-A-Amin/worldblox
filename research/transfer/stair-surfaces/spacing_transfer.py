"""Check all supported tagged stairways with overlapping independent ground returns."""
import json
import sys
from pathlib import Path

import numpy as np
from spacing import profile


def run(current, older, decisions, labels):
    observations = {r["feature"]:r["samples"] for r in older}
    choices = {r["feature"]:r for r in decisions["rows"]}
    counts = {r["feature"]:int(r["mapped_count"]) for r in labels if str(r["mapped_count"]).isdigit()}
    rows = []
    for r in current:
        fid = r["feature"]; decision = choices[fid]
        if fid not in counts or "repeated_riser" not in decision:
            continue
        held = np.asarray(observations[fid])
        if len(held)<8:
            continue
        x,z = held.T
        # Evaluate occupied 25-cm intervals equally despite differences in flight density.
        bins = (x/.25).astype(int)
        occupied = np.unique(bins)
        if len(occupied)<5 or np.ptp(x)<.5*r["length_m"]:
            continue
        scores = {}
        for method,count,variable in [("length",decision["baseline"],False),
                                     ("rise",decision["repeated_riser"],False),
                                     ("variable",decision["repeated_riser"],True),
                                     ("mapped",counts[fid],False),
                                     ("mapped_variable",counts[fid],True)]:
            bounds,h = profile(r["samples"],r["length_m"],count,variable)
            index = np.clip(np.searchsorted(bounds,x,side="right")-1,0,count-1)
            err = abs(h[index]-z)
            scores[method] = float(np.mean([np.median(err[bins==b]) for b in occupied]))
        rows.append(dict(feature=fid,older_cells=len(occupied),mapped=counts[fid],rise_count=decision["repeated_riser"],
                         length_count=decision["baseline"],errors_m=scores))
    summary = {k:float(np.mean([r["errors_m"][k] for r in rows])) for k in ("length","rise","variable","mapped","mapped_variable")}
    return dict(sites=len(rows),average_site_error_m=summary,rows=rows)


if __name__=="__main__":
    print(json.dumps(run(*[json.loads(Path(v).read_bytes()) for v in sys.argv[1:]]),indent=2))
