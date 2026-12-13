"""Run the existing classified survey crop in the Hilgard frame."""
from contextlib import redirect_stdout
import io
import json
import sys

import numpy as np

from inspect_bridge import FLIGHTS, HERE
from worldblox.grid import Grid

sys.path.insert(0, str(HERE.parent / "west-creek-bridge-v18"))
sys.path.insert(0, "research/berkeley/automatic-openings")

import fit_classes

report = json.loads((HERE / "geometry-readback.json").read_text())
fit_classes.HERE = HERE
fit_classes.frame = lambda: (Grid(report["bounds"]), np.array(report["a"]), report["length"],
                             np.array(report["axis"]), np.array(report["across"]))

for flight in FLIGHTS:
    # The reused helper prints Grinnell-specific fit diagnostics. Read only its raw crop.
    with redirect_stdout(io.StringIO()):
        fit_classes.crop(flight)
    old = HERE / f"grinnell-{flight}-all-classes.npz"
    target = HERE / f"hilgard-{flight}-all-classes.npz"
    old.replace(target)
    print(flight, len(np.load(target)["points"]))
