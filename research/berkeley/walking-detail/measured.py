"""Compile the evidence-backed walking scene from the unmodified geographic base."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import shapely
import trimesh
from generate import copy_scene, read_glb, sha, wire_glb, write_json
from shapely.geometry import LineString
from walk_ground import run as fit_terrain

from worldblox.export import add_local, store_glb
from worldblox.grid import Grid
from worldblox.survey import prepare_survey


def retaining_walls(base, grid, survey):
    responses = json.loads((base / "sources.json").read_bytes())["map"][
        "responses_sha256"
    ]
    objects = {}
    for url, digest in responses.items():
        path = Path(".cache/osm") / (
            hashlib.sha256(url.encode()).hexdigest()[:24] + ".json"
        )
        data = path.read_bytes()
        if sha(data) != digest:
            raise ValueError("Source map changed")
        for o in json.loads(data)["elements"]:
            objects[o["type"], o["id"]] = o
    scene = trimesh.Scene()
    origin = np.array(
        json.loads((base / "manifest.json").read_bytes())[
            "assembled_origin_east_up_south_m"
        ]
    )
    records = []
    for (kind, ident), way in objects.items():
        tags = way.get("tags", {})
        if (
            kind != "way"
            or tags.get("barrier") != "retaining_wall"
            or tags.get("indoor") == "yes"
            or tags.get("layer", "0") != "0"
        ):
            continue
        nodes = [objects.get(("node", i)) for i in way["nodes"]]
        if None in nodes:
            continue
        line = LineString([grid.project(n["lon"], n["lat"]) for n in nodes])
        if line.length < 1 or not grid.polygon.covers(line):
            continue
        pts = np.asarray(shapely.segmentize(line, 1.0).coords)
        d = np.diff(pts, axis=0)
        pieces = []
        checks = []
        for a, b, ax in zip(pts[:-1], pts[1:], d):
            if np.linalg.norm(ax) < 0.02:
                continue
            ax = ax / np.linalg.norm(ax)
            normal = np.array([-ax[1], ax[0]])
            # Resolve bank sides independently from directly observed ground on two baselines.
            xy = np.stack(
                [p + normal * off for p in (a, b) for off in (-1.5, -0.75, 0.75, 1.5)]
            )
            z = survey.observed_ground(*xy.T).reshape(2, 4)
            if not np.isfinite(z).all():
                continue
            near = z[:, 2] - z[:, 1]
            far = z[:, 3] - z[:, 0]
            sign = np.sign(near[0])
            if (
                np.min(sign * near) < 0.38
                or np.min(sign * far) < 0.45
                or np.max(abs(far - near)) > 0.65
            ):
                continue
            lo = np.minimum(z[:, 1], z[:, 2])
            hi = np.maximum(z[:, 1], z[:, 2])
            # Thin backing occupies the higher bank; the exposed face follows the mapped line.
            edge = np.array([a, b, b, a])
            front = np.column_stack(
                (edge[:, 0], [lo[0], lo[1], hi[1], hi[0]], edge[:, 1])
            )
            back = front + np.array([normal[0], 0, normal[1]]) * 0.10 * sign
            verts = np.vstack([front, back])
            faces = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
            for i in range(4):
                j = (i + 1) % 4
                faces.extend([[i, j + 4, j], [i, i + 4, j + 4]])
            mesh = trimesh.Trimesh(verts, faces, process=False)
            if mesh.volume < 0:
                mesh.invert()
            mesh.visual.vertex_colors = [151, 146, 133, 255]
            pieces.append(mesh)
            check = survey.reference_ground(*xy.T).reshape(2, 4)
            ref = check[:, 2] - check[:, 1]
            checks.append(
                {
                    "length": float(np.linalg.norm(b - a)),
                    "measured_rise_m": float(near.mean()),
                    "older_rise_m": float(ref.mean())
                    if np.isfinite(ref).all()
                    else None,
                }
            )
        if pieces:
            add_local(
                trimesh.Scene(),
                scene,
                trimesh.util.concatenate(pieces),
                "retaining_w" + str(ident),
                origin,
                origin,
            )
            records.append({"id": ident, "segments": checks})
    return scene, records


def main(base, out, validator, landmark):
    # The prior and validation captures remain separate; validation never selects a wall segment.
    if out.exists():
        raise ValueError("Choose a fresh output directory")
    manifest = json.loads((base / "manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    if survey.provenance != json.loads((base / "sources.json").read_bytes())["survey"]:
        raise ValueError("Survey snapshot changed")
    read_glb(base / manifest["assembly"], manifest["assembly_sha256"])
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        terrain = work / "terrain"
        fit_terrain(base, base, terrain, True)
        tree, binary = read_glb(terrain / "campus.glb")
        blob = bytearray(binary)
        walls, records = retaining_walls(base, grid, survey)
        if records:
            store_glb(walls, work / "walls.glb")
            copy_scene(read_glb(work / "walls.glb"), tree, blob, lambda n: True, None)
        # Represent planar surfaces as planar in glTF. Keep the source texture and palette.
        import re

        for node in tree["nodes"]:
            if re.fullmatch(
                r"r\d+_c\d+_(concrete|brick|asphalt|pavers|wall)_\d+", node["name"]
            ) or node["name"].startswith("retaining_w"):
                for prim in tree["meshes"][node["mesh"]]["primitives"]:
                    prim["attributes"].pop("NORMAL", None)
        tree["scenes"][0]["nodes"] = list(range(len(tree["nodes"])))
        tree["buffers"][0]["byteLength"] = len(blob)
        stage = work / "stage"
        stage.mkdir()
        raw = wire_glb(tree, blob)
        (stage / "campus.glb").write_bytes(raw)
        manifest["assembly_sha256"] = sha(raw)
        write_json(stage / "manifest.json", manifest)
        final = work / "final"
        final.mkdir()
        if landmark:
            script = (
                Path(__file__).resolve().parents[1] / "south-hall/place_in_campus.py"
            )
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    str(stage),
                    str(landmark),
                    "--validator-module",
                    str(validator.resolve()),
                    "--campus-sha256",
                    sha(raw),
                    "--output",
                    str(final / "campus.glb"),
                ],
                check=True,
            )
            (final / "campus.json").rename(final / "landmark-placement.json")
        else:
            (stage / "campus.glb").rename(final / "campus.glb")
        (terrain / "terrain.json").rename(final / "terrain.json")
        write_json(final / "walls.json", records)
        final.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--validator", required=True, type=Path)
    p.add_argument("--landmark", type=Path)
    a = p.parse_args()
    main(a.base, a.output, a.validator, a.landmark)
