"""Report physical detail in pinned outdoor node/way data for an exported region."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit import audit


# Preserve tag values and element types. For example, tactile_paving=no is evidence
# of absence, while tactile_paving=yes on a crossing node provides no patch outline.
ATTRIBUTES = """
surface smoothness width est_width height min_height incline layer bridge tunnel
embankment cutting ford intermittent tidal seasonal leaf_type leaf_cycle species
circumference diameter_crown building:levels building:material building:colour
roof:shape roof:material roof:colour roof:height roof:direction roof:orientation
entrance door barrier fence_type wall material colour kerb kerb:height tactile_paving
crossing:markings crossing:signals crossing:island ramp ramp:wheelchair step_count
handrail handrail:left handrail:right sidewalk sidewalk:left sidewalk:right lanes
tracktype lit covered support bicycle_parking bench:material backrest
""".split()


def summarize(folder):
    result = audit(folder, ATTRIBUTES)
    values = defaultdict(lambda: defaultdict(Counter))
    for description, roles in result.pop("tag_inventory").items():
        element, tag = description.split(" ", 1)
        key, value = tag.split("=", 1)
        values[key][element][value] += sum(roles.values())
    result["values_by_attribute_and_element_type"] = {
        key: values.get(key, {}) for key in sorted(ATTRIBUTES)
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({str(p): summarize(p) for p in args.exports}, indent=2, sort_keys=True))
