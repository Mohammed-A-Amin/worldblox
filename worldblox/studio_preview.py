"""Pack static Worldblox GLBs as textured, local Roblox Studio previews."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from .grid import METERS_PER_STUD
from .studio import folder, put, put_bytes, texture_sources

RUNTIME = Path(__file__).with_name("data") / "studio"
TRIANGLE_LIMIT = 20_000
EXTENT_LIMIT = 2048
TEXTURE_LIMIT = 1024
BUILD_COMMAND = """return require(game:GetService("ReplicatedStorage").WorldbloxPreview.Build).build()"""


def inputs(source, tile_ids, standalone_scale):
    if source.suffix.lower() == ".glb":
        if tile_ids:
            raise ValueError("--tile requires a Worldblox manifest")
        return standalone_scale, [(None, source, np.zeros(3), None)]

    if source.suffix.lower() != ".json" or not tile_ids:
        raise ValueError("Specify a .glb or a Worldblox manifest with at least one --tile")
    info = json.loads(source.read_text())
    tiles = {tile["id"]: tile for tile in info["tiles"]}
    unknown = set(tile_ids) - tiles.keys()
    if unknown:
        raise ValueError("Unknown tile IDs: " + ", ".join(sorted(unknown)))
    result = []
    base = source.parent.resolve()
    for tile_id in sorted(set(tile_ids)):
        tile = tiles[tile_id]
        path = (base / tile["glb"]).resolve()
        if not path.is_relative_to(base):
            raise ValueError(f"{tile_id}: tile path is outside the build directory")
        offset = np.asarray(tile["translation_in_assembled_m"], dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError(f"{tile_id}: malformed tile translation")
        result.append((tile_id, path, offset, tile["sha256"]))
    return float(info["meters_per_stud"]), result


def check_glb(stream):
    magic, version, length, header_size, kind = struct.unpack("<4sIII4s", stream.read(20))
    if (magic, version, kind) != (b"glTF", 2, b"JSON") or header_size > length - 20:
        raise ValueError("Expected a glTF 2.0 binary file")
    header = json.loads(stream.read(header_size))
    stream.seek(0)
    if header.get("extensionsRequired") or header.get("animations") or header.get("skins"):
        raise ValueError("This preview supports static GLBs without required extensions or skins")
    if any("uri" in resource for key in ("buffers", "images") for resource in header.get(key, [])):
        raise ValueError("Buffers and images must be embedded in the GLB")
    for p in (p for mesh in header.get("meshes", []) for p in mesh["primitives"]):
        if p.get("mode", 4) != 4 or p.get("targets"):
            raise ValueError("This preview supports static triangle primitives")
    for m in header.get("materials", []):
        if (m.get("extensions") or m.get("alphaMode", "OPAQUE") != "OPAQUE"
                or "occlusionTexture" in m or "emissiveTexture" in m
                or any(m.get("emissiveFactor", []))):
            raise ValueError("Unsupported material features in " + m.get("name", "unnamed material"))
        pbr = m.get("pbrMetallicRoughness", {})
        normal = m.get("normalTexture", {})
        if normal.get("scale", 1) != 1:
            raise ValueError("Only unit-strength normal maps are supported")
        for spec in (pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), normal):
            if not spec:
                continue
            if spec.get("texCoord", 0) != 0 or spec.get("extensions"):
                raise ValueError("Only untransformed TEXCOORD_0 texture coordinates are supported")
            tex = header["textures"][spec["index"]]
            sampler = header["samplers"][tex["sampler"]] if "sampler" in tex else {}
            if any(sampler.get(axis, 10497) != 10497 for axis in ("wrapS", "wrapT")):
                raise ValueError("Only repeat wrapping is supported")
            if sampler.get("magFilter") == 9728 or sampler.get("minFilter") in (9728, 9984, 9986):
                raise ValueError("Nearest-neighbor filtering is unsupported")
    return header


def face_batches(vertices, faces, indices, extent_limit=EXTENT_LIMIT):
    xyz = vertices[faces[indices]]
    points = xyz.reshape(-1, 3)
    spans = np.ptp(points, axis=0)
    if len(indices) <= TRIANGLE_LIMIT and spans.max() <= extent_limit:
        yield indices
        return
    if len(indices) == 1:
        raise ValueError(f"Single triangle exceeds the {extent_limit:,}-stud chunk size limit")
    centroids = xyz.mean(axis=1)[:, spans.argmax()]
    ordered = indices[np.argsort(centroids, kind="stable")]
    middle = len(ordered) // 2
    yield from face_batches(vertices, faces, ordered[:middle], extent_limit)
    yield from face_batches(vertices, faces, ordered[middle:], extent_limit)


def normalize(values):
    length = np.linalg.norm(values, axis=1)
    if not np.isfinite(length).all() or np.any(length <= 1e-12):
        raise ValueError("Invalid authored vertex normals")
    return values / length[:, None]


def pack_corners(attributes):
    tables, indices, counts = [], [], []
    for values, dtype in attributes:
        # Position, normal, UV and color each have their own corner index.
        unique, inverse = np.unique(values.reshape(-1, values.shape[-1]).astype(dtype),
                                    axis=0, return_inverse=True)
        counts.append(len(unique))
        tables.append(unique.tobytes())
        indices.append(inverse.reshape(-1, 3).astype("<u2"))
    tables.append(np.stack(indices, axis=2).tobytes())
    return b"".join(tables), counts


def material_maps(material, images, meta):
    maps = {}
    for role, image in texture_sources(material):
        if max(image.size) > TEXTURE_LIMIT:
            raise ValueError(f"{role} is {image.width}x{image.height}, above the "
                             f"{TEXTURE_LIMIT}-pixel local PBR limit")
        if role == "ColorMap":
            # This renderer accepts OPAQUE materials. Alpha bytes in their GLB are ignored.
            image.putalpha(255)
        rgba = image.tobytes()
        key = hashlib.sha256(str(image.size).encode() + rgba).hexdigest()
        if key not in meta["images"]:
            put_bytes(images, key, rgba)
            meta["images"][key] = list(image.size)
        maps[role] = key
    return maps


def color_bytes(raw):
    raw = np.asarray(raw)
    if raw.dtype.kind == "u":
        raw = raw / np.iinfo(raw.dtype).max
    if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Invalid glTF vertex colors")
    if raw.shape[1] == 3:
        raw = np.column_stack((raw, np.ones(len(raw))))
    if raw.shape[1] != 4:
        raise ValueError("Expected RGB or RGBA vertex colors")
    raw = np.rint(raw * 255).astype("u1")
    raw[:, 3] = 255
    return raw


def pack_node(transform, mesh, authored, offset, scale, arrays, images, meta, node, tile,
              *, extent_limit=EXTENT_LIMIT):
    positions = trimesh.transform_points(mesh.vertices, transform) / scale + offset / scale
    faces = np.asarray(mesh.faces)
    if np.linalg.det(transform[:3, :3]) < 0:
        faces = faces[:, ::-1]
    if not len(faces) or not np.isfinite(positions).all():
        raise ValueError("Expected a nonempty mesh with finite positions")

    shading = authored.get("vertex_normals")
    if shading is not None:
        shading = normalize(np.asarray(shading) @ np.linalg.inv(transform[:3, :3]))
    else:
        a, b, c = positions[faces].transpose(1, 0, 2)
        raw = np.cross(b - a, c - a)
        length = np.linalg.norm(raw, axis=1)
        # Keep zero-area source faces and assign a defined normal where they have no plane.
        raw[length <= 1e-12] = (0, 1, 0)
        flat = normalize(raw)

    visual = mesh.visual
    maps, double_sided = {}, False
    colors = authored.get("vertex_colors")
    uv = np.zeros((len(positions), 2))
    if visual.kind == "texture":
        if "color" in visual.vertex_attributes:
            raise ValueError("Combined vertex colors and PBR maps are unsupported")
        material = visual.material
        maps = material_maps(material, images, meta)
        double_sided = bool(material.doubleSided)
        if visual.uv is not None:
            uv = visual.uv.copy()
            uv[:, 1] = 1 - uv[:, 1]  # Undo trimesh's conversion from glTF's top-left origin.
        elif material.baseColorTexture or material.normalTexture or material.metallicRoughnessTexture:
            raise ValueError("Missing texture coordinates")
    if not np.isfinite(uv).all():
        raise ValueError("Nonfinite UV coordinates")
    if colors is not None:
        colors = color_bytes(colors)

    bounds = []
    batches = face_batches(positions, faces, np.arange(len(faces)), extent_limit)
    for chunk, ids in enumerate(batches, start=1):
        corners = faces[ids]
        xyz = positions[corners]
        points = xyz.reshape(-1, 3)
        lo, hi = points.min(axis=0), points.max(axis=0)
        center = (lo + hi) / 2
        normals = shading[corners] if shading is not None else np.repeat(flat[ids, None], 3, axis=1)
        attributes = [(xyz - center, "<f4"), (normals, "<f4"), (uv[corners], "<f4")]
        if colors is not None:
            attributes.append((colors[corners], "u1"))
        packed, counts = pack_corners(attributes)
        key = f"mesh_{len(meta['meshes']):05}"
        put_bytes(arrays, key, packed)
        meta["meshes"].append(dict(node=node, tile=tile, key=key, chunk=chunk,
                                   center=center.tolist(), counts=counts, faces=len(ids),
                                   maps=maps, doubleSided=double_sided))
        bounds.append((lo, hi))
    return bounds


def pack(source, destination, *, tiles=(), meters_per_stud=METERS_PER_STUD):
    scale, sources = inputs(source, tiles, meters_per_stud)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Meters per stud must be positive and finite")
    root, payload, arrays, images, meta = preview_document(destination.stem, scale)
    bounds = []
    for tile, model, offset, expected in sources:
        with model.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected is not None and digest != expected:
                raise ValueError(f"SHA-256 mismatch for {tile}")
            stream.seek(0)
            header = check_glb(stream)
            decoded = trimesh.exchange.gltf.load_glb(stream, process=False)
        scene = trimesh.load_scene(decoded, process=False)
        meta["sources"].append(dict(file=model.name, sha256=digest, tile=tile, offsetM=offset.tolist()))
        if any("TANGENT" in p["attributes"] for m in header["meshes"] for p in m["primitives"]):
            meta["warnings"].append(f"{model.name}: Studio derives tangent frames from the UVs and normals")
        for node in sorted(scene.graph.nodes_geometry):
            transform, geometry = scene.graph[node]
            try:
                if not np.isfinite(transform).all() or abs(np.linalg.det(transform[:3, :3])) < 1e-12:
                    raise ValueError("Invalid node transform")
                bounds.extend(pack_node(transform, scene.geometry[geometry], decoded["geometry"][geometry],
                                        offset, scale, arrays, images, meta, node, tile))
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"{model.name}, {node}: {exc}") from exc
    return write_preview(root, payload, meta, bounds, destination)


def pack_compiled_region(scene, destination, source_sha256):
    """Package the compiler's prepared scene as native terrain and building meshes."""
    from .export import uses_flat_normals

    root, payload, arrays, images, meta = preview_document(destination.stem, METERS_PER_STUD)
    meta["sources"].append(dict(file="map and survey snapshot", sha256=source_sha256))
    bounds = []
    for node in sorted(scene.graph.nodes_geometry):
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        authored = {}
        if not uses_flat_normals(key):
            authored["vertex_normals"] = mesh.vertex_normals
        if mesh.visual.kind == "vertex":
            authored["vertex_colors"] = mesh.visual.vertex_colors
        terrain = node.endswith("_ground")
        start = len(meta["meshes"])
        bounds.extend(pack_node(transform, mesh, authored, np.zeros(3), METERS_PER_STUD,
                                arrays, images, meta, node, None,
                                extent_limit=128 if terrain else EXTENT_LIMIT))
        walkable = terrain or node.endswith("_building") or any(
            f"_{material}_" in node for material in ("pavers","concrete","brick","asphalt","gravel"))
        for entry in meta["meshes"][start:]:
            entry["walkable"] = walkable
    write_preview(root, payload, meta, bounds, destination)
    write_launcher(destination, meta)
    return meta


def preview_document(title, scale):
    root = ET.Element("roblox", version="4")
    folder(root, "Workspace", "Workspace")
    payload = folder(folder(root, "ReplicatedStorage", "ReplicatedStorage"),
                     "Folder", "WorldbloxPreview")
    arrays = folder(payload, "Folder", "Geometry")
    images = folder(payload, "Folder", "Images")
    meta = dict(title=title,
                metersPerStud=scale, sources=[], meshes=[], images={}, warnings=[])
    return root, payload, arrays, images, meta

def write_preview(root, payload, meta, bounds, destination):
    if not bounds:
        raise ValueError("No visible triangle meshes in the selected scene")
    bounds = np.asarray(bounds)
    meta["bounds"] = [bounds[:, 0].min(axis=0).tolist(), bounds[:, 1].max(axis=0).tolist()]
    meta["triangles"] = sum(m["faces"] for m in meta["meshes"])
    put(payload, "manifest", json.dumps(meta, separators=(",", ":")))
    script = folder(payload, "ModuleScript", "Build")
    ET.SubElement(script.find("Properties"), "ProtectedString", name="Source").text = (
        RUNTIME / "preview.luau").read_text()
    player = folder(root, "StarterPlayer", "StarterPlayer")
    player_scripts = folder(player, "StarterPlayerScripts", "StarterPlayerScripts")
    camera = folder(player_scripts, "LocalScript", "PreviewCamera")
    ET.SubElement(camera.find("Properties"), "ProtectedString", name="Source").text = (
        RUNTIME / "play_camera.luau").read_text()
    destination.parent.mkdir(exist_ok=True, parents=True)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="GLB or Worldblox manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile", action="append", default=[])
    parser.add_argument("--meters-per-stud", type=float, default=METERS_PER_STUD)
    parser.add_argument("--name", default="Worldblox Preview", help="Place filename without extension")
    args = parser.parse_args()
    if not args.name.strip() or any(ch in args.name for ch in "/\\"):
        parser.error("--name must be a filename")
    place = args.output / (args.name + ".rbxlx")
    try:
        meta = pack(args.source, place, tiles=args.tile, meters_per_stud=args.meters_per_stud)
    except (OSError, ValueError, TypeError, KeyError, struct.error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    write_launcher(place, meta)
    print(f"{place}: {meta['triangles']:,} triangles, {len(meta['meshes'])} MeshParts, "
          f"{len(meta['images'])} distinct images")
    for warning in meta["warnings"]:
        print(warning)


def write_launcher(place, meta):
    (place.parent / "conversion.json").write_text(
        json.dumps({"place": place.name, **meta}, indent=2) + "\n")
    shutil.copyfile(RUNTIME / "open_preview.py", place.parent / "open_preview.py")
    launch = place.parent / "Open in Roblox Studio.command"
    launch.write_text('#!/bin/zsh\nset -eu\ncd -P -- "$(dirname -- "$0")"\nexec python3 open_preview.py\n')
    launch.chmod(0o755)

if __name__ == "__main__":
    main()
