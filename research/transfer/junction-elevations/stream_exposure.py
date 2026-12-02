"""Measure the visible water surface near each deck in the assembled campus meshes."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely

from deck_exposure import connections, read_heights


def run(base, candidate):
    _, network, _, _ = connections(base, Path(".cache/osm"))
    grades = json.loads((candidate / "auto-bridge-grade.json").read_bytes())
    report = {}
    for fid, grade in grades.items():
        if grade["status"] != "packaged":
            continue
        deck = network[fid].geometry
        near = deck.buffer(5).difference(deck.buffer(.15))
        west, north, east, south = near.bounds
        x, z = np.meshgrid(np.arange(west, east, .1), np.arange(north, south, .1))
        inside = shapely.contains_xy(near, x, z)
        xy = np.column_stack((x[inside], z[inside]))
        states = []
        row = report[fid] = {}
        for folder in (base, candidate):
            water = read_heights(folder, xy, {"water"})
            land = read_heights(folder, xy, {"ground","grass"})
            visible = np.isfinite(water) & np.isfinite(land) & (water > land)
            states.append(visible)
            row[folder.name] = dict(water_probes=int(np.isfinite(water).sum()),
                                    above_land=int(visible.sum()))
        row["newly_hidden_m2"] = round(.01 * float((states[0] & ~states[1]).sum()), 2)
        row["newly_exposed_m2"] = round(.01 * float((states[1] & ~states[0]).sum()), 2)
    (candidate / "stream-exposure.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
