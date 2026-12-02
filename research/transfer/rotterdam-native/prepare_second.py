"""Prepare the preselected second block and same flat survey-roof control without reference heights."""

import argparse
from pathlib import Path

import numpy as np
import shapely
import trimesh
from replay import HERE, RECEIPT, read, sha, verify

from research.transfer.rotterdam.roof_transfer import footprint, read_surface
from worldblox.cityjson_buildings import convert
from worldblox.export import write_json
from worldblox.terrain_fit import raster_centers

URL = "https://api.3dbag.nl/collections/pand/items?bbox=90400,436075,90490,436165&limit=100"
CITY_SHA = "e0f35f01ee67f757abc6d3f515eadcb237e62129feba7e9c78ad25e4153d7a14"


def prepare(folder, reference):
    page = verify(folder / "rotterdam.json", CITY_SHA)
    doc = read(page)
    parents = {f["id"] for f in doc["features"]}
    object_ids = {k for f in doc["features"] for k in f["CityObjects"]}
    initial = {r["id"] for r in read(HERE / "results.json")["records"]}
    if (
        initial & parents
        or len(object_ids) < doc["numberMatched"]
        or any(x["rel"] == "next" for x in doc["links"])
        or len(parents) != doc["numberReturned"]
    ):
        raise ValueError("Overlapping or incomplete source population")
    asset, meta = convert(
        doc,
        source_url=URL,
        credit="© 3DBAG by tudelft3d and 3DGI",
        credit_url="https://docs.3dbag.nl/en/copyright/",
        license_url="https://creativecommons.org/licenses/by/4.0/",
    )
    (folder / "buildings.glb").write_bytes(asset)
    meta["source_sha256"] = CITY_SHA
    write_json(folder / "buildings.json", meta)
    hashes = read(RECEIPT)["source_surfaces_sha256"]
    for file in ("ahn5-dsm.tif", "ahn4-dsm.zip"):
        source = reference / file
        target = folder / file
        if not target.exists():
            target.symlink_to(source.resolve())
    native_bounds = np.array(meta["native_bounds_m"])
    sites = raster_centers(native_bounds[:, :2].ravel(), 0.5, (0.25, 0.25))
    construction = read_surface(
        verify(folder / "ahn5-dsm.tif", hashes["construction"]), sites
    )
    origin = np.array(meta["origin_native_east_north_up_m"])
    xz = (sites - origin[:2]) * [1, -1]
    original = trimesh.load(
        folder / "buildings.glb", force="scene", process=False, skip_materials=True
    )
    scene = trimesh.Scene()
    for row in meta["nodes"]:
        if row["kind"] != "RoofSurface":
            continue
        n = row["node"]
        trans, key = original.graph[n]
        m = original.geometry[key].copy()
        m.apply_transform(trans)
        inside = shapely.contains_xy(footprint(m).buffer(-1), *xz.T) & np.isfinite(
            construction
        )
        m.vertices[:, 1] = (
            np.median(construction[inside]) - origin[2]
            if inside.any()
            else np.median(m.vertices[:, 1])
        )
        scene.add_geometry(m, node_name=n, geom_name=n)
    (folder / "roof-transfer").mkdir(exist_ok=True)
    flat = folder / "roof-transfer/roofs-flat.glb"
    scene.export(flat)
    write_json(
        folder / "source-receipt.json",
        {
            "source_glb_sha256": meta["sha256"],
            "recorded_3dbag_source_sha256": CITY_SHA,
            "roofs_glb_sha256": {"flat": sha(flat)},
            "source_surfaces_sha256": hashes,
            "protocol_sha256": sha(HERE / "second-protocol.md"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--surfaces", type=Path, default=Path("build/rotterdam-cityjson"))
    args = p.parse_args()
    prepare(args.folder, args.surfaces)
