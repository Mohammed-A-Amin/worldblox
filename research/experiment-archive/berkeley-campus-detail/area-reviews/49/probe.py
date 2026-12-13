"""Replay the two local survey extracts from the exact cached campus flights."""
import numpy as np
from shapely.geometry import Point

from measure import HERE, ORIGIN
from returns_fit import extract
from worldblox.grid import Grid


def main():
    region=Point(*(ORIGIN[[0,2]]+[78,-266])).buffer(25)
    for label,flight in [("primary","CA_AlamedaCo_3_2021"),("heldout","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
        points=extract(Grid(),region,flight,classes=tuple(range(32)))
        np.savez_compressed(HERE/(label+".npz"),points=points)
        print(label,len(points))


if __name__=="__main__":
    main()
