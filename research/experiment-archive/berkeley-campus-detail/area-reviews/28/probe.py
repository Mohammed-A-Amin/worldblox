"""Read the two selected native roofs in the survey frame."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import shapely
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "10"))
from inspect_area import load_mesh, native_blobs

IDS = ("w24024508", "r21101411")
BASES = (Path("build/berkeley-campus-detail/complete"), Path("build/berkeley-native-p516"))


def read(path):
    return json.loads(path.read_text())


def load_roofs(base):
    place_dir = base / "Roblox Studio/Campus"
    manifest = read(base / "Rebuilt/geometry/manifest.json")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    entries = [
        row for row in read(place_dir / "conversion.json")["meshes"]
        if any(f"_{ident}_" in row["node"] for ident in IDS)
    ]
    blobs = native_blobs({row["key"] for row in entries}, next(place_dir.glob("*.rbxlx")))
    by_id = {
        ident: {row["node"]: load_mesh(row, blobs[row["key"]], origin, manifest["meters_per_stud"])
                for row in entries if f"_{ident}_" in row["node"]}
        for ident in IDS
    }
    return manifest, by_id


def roof_mesh(nodes):
    return trimesh.util.concatenate(
        [mesh for name, mesh in nodes.items() if name.endswith("_building-roof-finish")
         and not name.startswith("Collision-")]
    )


def main():
    manifest, meshes = load_roofs(BASES[0])
    grid = Grid(manifest["bounds_wsen"])
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="alameda")
    features, scenery, _ = load_map(grid, Path(".cache/osm"), building_passages=True)
    polygons = {ident: polygon for ident, polygon, _ in features if ident in IDS}
    print(json.dumps(survey.provenance, indent=2))
    for ident, polygon in polygons.items():
        lo_x, lo_z, hi_x, hi_z = polygon.bounds
        x = np.arange(np.floor(lo_x)-1.75, np.ceil(hi_x)+2, .5)
        z = np.arange(np.floor(lo_z)-1.75, np.ceil(hi_z)+2, .5)
        gx, gz = np.meshgrid(x, z)
        probes = np.c_[gx.ravel(), gz.ravel()]
        roof = roof_mesh(meshes[ident])
        inside = shapely.contains_xy(polygon, gx, gz)
        current = survey.surface(gx, gz)
        older = survey.reference_surface(gx, gz)
        built = mesh_heights(roof, probes).reshape(gx.shape)
        print(ident, polygon.wkt, "roof bounds", roof.bounds.tolist())
        print("survey quantiles", *(np.nanquantile(img[inside], [0,.1,.5,.9,1]).tolist()
                                    for img in (current, older, built)))
        print("construction vs holdout", np.nanquantile(np.abs(current[inside]-older[inside]),[.5,.9,.99]))
        images = [survey.color(gx, gz)]
        for image, lower, upper in [(current,99,116),(older,99,116),(built,99,116),
                                    (built-older,-10,10),(current-older,-5,5)]:
            scale = np.nan_to_num(np.clip((image-lower)/(upper-lower),0,1))
            rgb = np.stack([scale, 1-np.abs(scale-.5)*2, 1-scale], axis=-1) * 255
            rgb[~np.isfinite(image)] = 0
            rgb[~inside] *= .3
            images.append(rgb.astype("uint8"))
        sheet = Image.new("RGB", (3*gx.shape[1]*3, 2*(gx.shape[0]*3+18)))
        draw = ImageDraw.Draw(sheet)
        for index, (label, image) in enumerate(zip(
            ["NAIP", "2021 LiDAR", "2018–19 LiDAR", "complete geometry", "complete minus holdout",
             "2021 minus holdout"], images,
        )):
            panel = Image.fromarray(image).resize((gx.shape[1]*3,gx.shape[0]*3), Image.Resampling.NEAREST)
            px, pz = index % 3 * panel.width, index // 3 * (panel.height+18)
            sheet.paste(panel, (px,pz+18))
            draw.text((px+4,pz+3), label, fill="white")
        sheet.save(OUT / f"{ident}-sources.jpg")
        np.savez_compressed(OUT / f"{ident}-diagnostic.npz", x=x,z=z,built=built,primary=current,older=older)
    

if __name__ == "__main__":
    main()
