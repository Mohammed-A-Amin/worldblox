"""Shared relief modules for the Berkeley geometry families."""

from pathlib import Path
import runpy

import numpy as np
import trimesh

from worldblox.grid import METERS_PER_STUD


def expand(kits, *, art_directed=False):
    source = Path(__file__).resolve().parents[1] / "native-sproul/facade_assets.py"
    Mesh = runpy.run_path(str(source))["Mesh"]
    material = kits["Sash"].visual.material
    modules = {}

    masonry = modules["MasonrySash"] = Mesh()
    masonry.box(0, 0, -.08, 6.2, 7.6, .24, "recess")
    masonry.box(0, .04, -.25, 4.45, 5.75, .12, "glass")
    for x in (-2.55, 2.55):
        masonry.box(x, .03, -.5, .67, 6.6, .94, "stone")
    masonry.box(0, 3.52, -.49, 6.13, .68, 1.12, "stone")
    masonry.box(0, -3.48, -.53, 6.38, .58, 1.22, "stone")
    masonry.box(0, 0, -.34, 4.6, .14, .21, "bronze")
    masonry.box(0, 0, -.34, .14, 5.76, .21, "bronze")

    fin = modules["ConcreteFin"] = Mesh()
    fin.box(0, 0, -.19, 8.4, 6.8, .49, "recess")
    for x in (-2.58, 0, 2.58):
        fin.box(x, .12, -.47, 2.47, 5.85, .13, "glass")
    for x in (-3.89, -1.26, 1.26, 3.89):
        fin.box(x, 0, -.74, .35, 7.1, 1.7, "stone")
    for y in (-3.33, 3.33):
        fin.box(0, y, -.48, 8.05, .28, 1.0, "stone")

    grid = modules["GridWindow"] = Mesh()
    grid.box(0, 0, -.12, 8, 6.0, .27, "recess")
    for x in (-2.6, 0, 2.6):
        for y in (-1.42, 1.42):
            grid.box(x, y, -.28, 2.47, 2.7, .14, "lightglass" if x == 0 else "glass")
    for x in (-3.87, -1.3, 1.3, 3.87):
        grid.box(x, 0, -.39, .14, 5.77, .33, "bronze")
    grid.box(0, 0, -.39, 7.78, .15, .32, "bronze")

    ribbon = modules["Ribbon"] = Mesh()
    ribbon.box(0, 0, -.04, 7.6, 3.45, .26, "recess")
    for x in (-2.47, 0, 2.47):
        ribbon.box(x, 0, -.22, 2.35, 2.9, .14, "glass")
    ribbon.box(0, -1.69, -.24, 7.7, .2, .64, "stone")

    bay = modules["BayWindow"] = Mesh()
    bay.box(0, -.01, -.14, 7.6, 7.2, .37, "recess")
    for x in (-2.5, 0, 2.5):
        bay.box(x, .09, -.82 if x == 0 else -.47, 2.43, 5.74, .93, "glass")
    for x in (-3.7, -1.26, 1.26, 3.7):
        bay.box(x, .12, -.65, .18, 6.4, .96, "wood")
    for y in (-3.41, 3.41):
        bay.box(0, y, -.57, 7.7, .44, 1.28, "stone")

    sill = modules["SillBand"] = Mesh()
    sill.box(0, .03, -.07, 4, .23, .76, "stone")
    sill.box(0, -.13, -.01, 4, .1, .51, "shadow")

    if art_directed:
        twin = modules["StoneTwin"] = Mesh()
        twin.box(0,0,-.07,8.5,8.0,.25,"stone")
        for x in (-1.91,1.91):
            twin.box(x,.10,-.23,3.30,6.30,.23,"shadow")
            twin.box(x,.10,-.365,2.95,5.95,.09,"lightglass")
            twin.box(x,.20,-.44,3.0,.18,.25,"bronze")
            twin.box(x,.10,-.44,.12,6.05,.24,"bronze")
        twin.box(0,3.93,-.54,8.78,.50,1.20,"stone")
        twin.box(0,-3.89,-.51,8.88,.42,1.15,"stone")

        brick = modules["BrickTwin"] = Mesh()
        for x in (-1.65,1.65):
            brick.box(x,0,-.16,2.94,7.25,.30,"wood")
            brick.box(x,0,-.34,2.3,6.54,.13,"glass")
            brick.box(x,.49,-.46,2.45,.19,.26,"bronze")
        brick.box(0,3.58,-.41,7.11,.48,.86,"stone")
        brick.box(0,-3.61,-.52,7.17,.44,1.12,"stone")

        tall = modules["TallSash"] = Mesh()
        tall.box(0,0,-.15,4.8,7.9,.42,"stone")
        tall.box(0,0,-.38,3.63,6.65,.09,"lightglass")
        for y in (-1.26,1.5):
            tall.box(0,y,-.51,3.72,.16,.30,"bronze")
        tall.box(0,0,-.52,.15,6.66,.29,"bronze")
        tall.box(0,-3.96,-.45,5.15,.47,.95,"stone")

        studio = modules["StudioBay"] = Mesh()
        studio.box(0,0,-.2,8.7,7.0,.57,"shadow")
        for x in (-2.76,0,2.76):
            studio.box(x,.18,-.50,2.61,5.88,.19,"lightglass")
        for x in (-4.2,-1.39,1.39,4.2):
            studio.box(x,0,-.66,.23,6.62,.42,"bronze")
        studio.box(0,-2.90,-.63,8.55,.62,.46,"wood")

        course = modules["BaseCourse"] = Mesh()
        course.box(0,-.10,-.015,4.0,2.0,.50,"recess")
        course.box(0,.94,-.20,4.0,.23,.59,"stone")
        belt = modules["BeltCourse"] = Mesh()
        belt.box(0,-.095,-.12,4.0,.22,.57,"recess")
        belt.box(0,.07,-.22,4.0,.18,.81,"stone")
        pier = modules["WallPier"] = Mesh()
        pier.box(0,0,-.22,1.12,8.0,.58,"recess")
        pier.box(0,3.85,-.33,1.5,.42,.83,"stone")
        pier.box(0,-3.85,-.31,1.42,.36,.79,"stone")

    for name, mesh in modules.items():
        uv = np.array(mesh.uv)
        uv[:, 1] = 1-uv[:, 1]
        kits[name] = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices)*METERS_PER_STUD, faces=mesh.faces,
            vertex_normals=mesh.normals,
            visual=trimesh.visual.texture.TextureVisuals(uv=uv, material=material),
            process=False,
        )
    return kits
