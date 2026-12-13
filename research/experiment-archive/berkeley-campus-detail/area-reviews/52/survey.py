"""Reproduce the local return and class-2 point crops from pinned raw EPT nodes."""
from native import *
from shapely import Point
from worldblox.grid import Grid

sys.path.insert(0, "research/transfer/return-roofs")
from returns_fit import extract

for year, flight in [("2021", "CA_AlamedaCo_3_2021"),
                     ("2018", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
    for label, classes in [("survey", tuple(range(32))), ("ground-class2", (2,))]:
        pts = extract(Grid(), Point(MOUTH).buffer(5), flight, classes=classes,
                      point_source_ids=True, intensity=True)
        np.savez_compressed(HERE/f"{year}-{label}.npz", points=pts)
        print(year, label, len(pts))
