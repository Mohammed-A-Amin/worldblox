"""Compare available image-derived path edges between 2017 and 2020 captures."""

import json
import numpy as np
from grade import HERE, stats


def main():
    earlier = json.loads((HERE / "repeat-references.json").read_bytes())
    recent = json.loads((HERE / "evaluation.json").read_bytes())["cases"]
    known = {(r["id"], r["region"]): r for r in recent}
    records = []
    widths = []
    edges = []
    centers = []
    for r in earlier:
        q = known[(r["id"], r["region"])]
        common = [k for k in ("left", "right") if r[k] is not None and q[k] is not None]
        ed = [abs(r[k] - q[k]) for k in common]
        edges.extend(ed)
        w = c = None
        if len(common) == 2:
            w = abs((r["right"] - r["left"]) - (q["right"] - q["left"]))
            c = abs(np.mean([r["left"], r["right"]]) - np.mean([q["left"], q["right"]]))
            widths.append(w)
            centers.append(c)
        records.append(
            {
                "id": r["id"],
                "region": r["region"],
                "common_sides": common,
                "absolute_side_differences_m": ed,
                "absolute_width_difference_m": w,
                "absolute_center_difference_m": c,
            }
        )
    out = {
        "both_reference_sources": "City of Berkeley 2017 and 2020 3-inch orthophotos. Same human-equivalent interpreter; sample stratified by 2020 edge visibility. Three years of physical changes, seasonal visibility and aerial horizontal registration contribute to differences; these are agreement measurements, not field accuracy.",
        "cases_drawn": len(records),
        "common_side_differences": stats(edges),
        "common_width_differences": stats(widths),
        "common_center_differences": stats(centers),
        "cases": records,
    }
    (HERE / "repeat-evaluation.json").write_text(
        json.dumps(out, indent=1, sort_keys=True) + "\n"
    )
    print(
        {k: v for k, v in out.items() if k not in ("cases", "both_reference_sources")}
    )


if __name__ == "__main__":
    main()
