"""Locate the longitudinal Grinnell wooden deck and its approaching pavement."""
import json

from scipy.stats import theilslopes
import numpy as np

from benchmark_native import load_place, once
from grade_native_crossings import local_meshes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

from screen import BASE, FLIGHTS, HERE, MAP, path_catalog

PID = 234529359


def frame():
    grid=Grid()
    route=path_catalog(grid)[PID]
    origin,end=np.array(route.coords)
    length=route.length
    axis=(end-origin)/length
    across=np.array([-axis[1],axis[0]])
    return grid, origin, length, axis, across


def main():
    grid, origin, length, axis, across = frame()
    source = once(BASE)
    loaded = load_place(source)
    local=local_meshes(BASE, origin+axis*length/2, length/2+10, packed=loaded)
    fit = []
    for flight in FLIGHTS:
        cloud=np.load(HERE/f"{PID}-{flight}.npz")["cloud"]
        xy=cloud[:,:2]-origin
        stations=xy@axis
        lateral=xy@across
        h=cloud[:,2]
        allowed=(abs(lateral)<.45)&(stations>1)&(stations<length-1)&(h>63.5)&(h<64.2)
        x,y=stations[allowed],h[allowed]
        choose=np.sort(np.unique(np.floor(x)))
        print(flight)
        for i in choose:
            sel=(x>=i)&(x<i+1)
            print(i,len(x[sel]),np.round(np.quantile(y[sel],[.1,.5,.9]),3))
        slope, b, _, _ = theilslopes(y,x,method="joint")
        fit.append((slope,b))
        print("linear fit",slope,b)
        for s in np.arange(-4, length+4,.5):
            m = abs(stations-s)<.50
            if not np.any(m):
                continue
            row=[]
            for lane in np.arange(-3,3.1,.25):
                picked = m&(abs(lateral-lane) <.25)&(abs(h-(s*fit[0][0]+fit[0][1]))<.12)
                row.append(int(picked.sum()))
            print(round(s,2),row)
    st=np.arange(-5,length+5,.25)
    pts=origin+st[:,None]*axis
    w=mesh_heights(local["walking"],pts)
    g=mesh_heights(local["ground"],pts)
    print("packed access stations")
    for s,p,q in zip(st,w,g,strict=True):
        if s<1.5 or s>length-1.5:
            print(round(s,2),round(p,3),round(q,3))
    elements=json.loads(MAP.read_bytes())["elements"]
    bridge=next(r for r in elements if r["type"]=="way" and r["id"]==PID)
    for r in elements:
        if r["type"]=="way" and set(r["nodes"]) & set(bridge["nodes"]):
            print(r["id"],r.get("tags"))
    np.savez_compressed(HERE/"grinnell-deck-fit.npz",fits=fit,station=st,packed=w,ground=g)


if __name__=="__main__":
    main()
