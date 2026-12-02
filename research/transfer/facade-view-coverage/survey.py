"""Use coarse construction-station walls as physical supports for multi-view apertures."""

import argparse
import sys
import xml.etree.ElementTree as ET
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
from experiment import (
    HERE,
    OUT,
    read,
    write_json,
    write_mesh,
)
from fit import DATA, cameras, lift, project
from geometry import VIEWS
from layout import augment, corners, pair_boxes
from multiplane import local_support
from plane_sweep import fit_vertical_plane
from shapely.geometry import box


def station_data(folder, station):
    entries = ET.parse(folder / "scan_alignment.mlp").getroot().findall(".//MLMesh")
    if not entries:
        raise ValueError("Missing registered survey")
    entry = next(e for e in entries if e.get("filename") == station)
    path = folder / entry.get("filename")
    transform = np.fromstring(entry.findtext("MLMatrix44"), sep=" ").reshape(4, 4)
    with path.open("rb") as f:
        header = []
        for raw in f:
            line = raw.decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        size = next(
            i for i, line in enumerate(header) if line.startswith("element vertex ")
        )
        n = int(header[size].split()[-1])
        if (
            header[1] != "format binary_little_endian 1.0"
            or header[size + 1 : size + 4]
            != ["property float x", "property float y", "property float z"]
            or not header[size + 4].startswith("element ")
        ):
            raise ValueError("Expected XYZ-only registered PLY")
        data = np.memmap(path, mode="r", dtype="<f4", offset=f.tell(), shape=(n, 3))
    return path, data, transform


def coarse_cells(folder):
    first = min(p.name for p in folder.glob("*.ply"))
    path, data, transform = station_data(folder, first)
    n = len(data)
    batch_keys = []
    batch_sums = []
    for offset in range(0, n, 250000):
        xyz = (
            np.asarray(data[offset : offset + 250000], float) @ transform[:3, :3].T
            + transform[:3, 3]
        )
        voxel = np.floor(xyz / 0.5).astype(np.int64) + 2**20
        if (voxel < 0).any() or (voxel >= 2**21).any():
            raise ValueError("Coordinates outside signed key range")
        key = (voxel[:, 0] << 42) | (voxel[:, 1] << 21) | voxel[:, 2]
        unique, inv, count = np.unique(key, return_inverse=True, return_counts=True)
        batch_keys.append(unique)
        batch_sums.append(
            np.column_stack([count, *[np.bincount(inv, weights=v) for v in xyz.T]])
        )
    keys, inv = np.unique(np.concatenate(batch_keys), return_inverse=True)
    sums = np.column_stack(
        [np.bincount(inv, weights=v) for v in np.vstack(batch_sums).T]
    )
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    return sums[:, 1:] / sums[:, [0]], {
        "source_station": path.name,
        "sha256": digest,
        "input_xyz": n,
        "cells": len(keys),
        "bytes": path.stat().st_size,
        "cell_size_m": 0.5,
    }


def ring_union(points, names, cams, boxes):
    mask = np.zeros(len(points), bool)
    for k in names:
        c = cams[k]
        uv, d = project(c["P"], points)
        w, h = boxes[k]["size"]
        visible = (
            (d > 0)
            & (np.linalg.norm(points - c["center"], axis=1) <= 30)
            & ((uv >= [0, 0]) & (uv < [w, h])).all(1)
        )
        for v in boxes[k]["windows"]:
            b = np.asarray(v["box"])
            delta = abs((uv - (b[:2] + b[2:]) / 2) / (b[2:] - b[:2])).max(1)
            mask |= visible & (delta <= 0.85) & (delta >= 0.38)
    return points[mask]


def options_for(names, cams, boxes, points):
    if not len(points):
        return [], []
    cloud = ring_union(points, names, cams, boxes)
    rest = cloud
    ref = names[0]
    uv, depth = project(cams[ref]["P"], cloud)
    rects = [np.asarray(v["box"]) for v in boxes[ref]["windows"]]
    peer_shapes = {k: [box(*r["box"]) for r in boxes[k]["windows"]] for k in names[1:]}
    opts = [[], []]
    for _ in range(5):
        model = fit_vertical_plane(rest)
        if model is None:
            break
        n, c, _ = model
        rest = rest[abs((rest - c) @ n) > 0.25]
        distance = abs((c - cams[ref]["center"]) @ n)
        quads = [lift(corners(b), cams[ref], n, c) for b in rects]
        tracks = pair_boxes(names, cams, quads, boxes, peer_shapes)
        if len(tracks) < 3:
            continue
        local = {
            i: peers
            for i, peers in tracks.items()
            if local_support(cloud, uv, depth, rects[i], n, c, min_cells=3)
        }
        for store, t in zip(opts, (tracks, local), strict=True):
            if t:
                quality = sum(s[1] for peers in t.values() for s in peers.values())
                store.append(((len(t), quality), n, c, quads, t, {}, float(distance)))
    return [sorted(opt, key=lambda v: v[0], reverse=True) for opt in opts]


def construct(region):
    if region == "facade":
        sys.path.insert(0, str(HERE.parent / "eth3d-facade"))
        import scene

        scene.bind_geometry()
        source = scene.SOURCE
        groups = {
            key: (
                scene.HERE / (key + "-selective.json"),
                scene.HERE / (key + "-construction.json"),
            )
            for key in ("a", "b")
        }
    else:
        source = DATA
        groups = {
            tag: (OUT / (tag + "-geometry.json"), OUT / (tag + "-boxes.json"))
            for tag in ("anchor307", "anchor308")
        }
        o = Path("build/etrims-windows")
        groups.update(
            {
                k: (o / (k + "-full-emitted.json"), o / (k + "-full-source.json"))
                for k in VIEWS
            }
        )
    stamp = perf_counter()
    cloud, log = coarse_cells(source / "dslr_scan_eval")
    log["read_seconds"] = perf_counter() - stamp
    out = {}
    for group, (geometry, boxfile) in groups.items():
        stamp = perf_counter()
        base, boxes = read(geometry), read(boxfile)
        names = base["construction_views"]
        cams = cameras(names, {k: boxes[k]["size"] for k in names})
        full, local = options_for(names, cams, boxes, cloud)
        arms = {}
        for tag, opts in (("missing", []), ("geometry", full), ("local", local)):
            g = augment(base, names, cams, boxes, opts, False)
            if tag == "missing" and g["openings"] != base["openings"]:
                raise ValueError("Missing survey changed baseline")
            file = OUT / ("survey-" + region + "-" + group + "-" + tag + ".glb")
            write_mesh(g, file)
            if tag == "missing" and g.get("mesh_sha256") != base.get("mesh_sha256"):
                raise ValueError("Missing survey altered compiled mesh")
            write_json(file.with_suffix(".json"), g)
            arms[tag] = {
                "sha256": g.get("mesh_sha256"),
                "openings": len(g["openings"]),
                "planes": g["planes"],
            }
        out[group] = {
            "arms": arms,
            "seconds": perf_counter() - stamp,
            "construction": names,
        }
    write_json(HERE / ("survey-" + region + "-seal.json"), {"scan": log, "groups": out})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("region", choices=("courtyard", "facade"))
    construct(p.parse_args().region)
