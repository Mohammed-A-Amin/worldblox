"""Convert static GLB surfaces into editable Roblox Parts and WedgeParts."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.sax.saxutils import escape

import numpy as np
import trimesh

from worldblox.grid import METERS_PER_STUD


@dataclass
class Solid:
    kind: str
    center: np.ndarray
    rotation: np.ndarray
    size: tuple
    rgba: tuple


def unit(vector):
    return vector / np.linalg.norm(vector)


def face_colors(mesh):
    """One sRGB color per triangle, sampling the base color image at its UV centroid."""
    visual = mesh.visual
    linear = np.ones((len(mesh.faces), 4))
    if visual.kind == "vertex":
        linear *= visual.vertex_colors[mesh.faces].mean(axis=1) / 255
    elif visual.kind == "face":
        linear *= visual.face_colors / 255
    elif visual.kind == "texture":
        mat = visual.material
        factor = mat.baseColorFactor
        if factor is not None:
            linear *= np.asarray(factor) / 255
        if "color" in visual.vertex_attributes:
            color = visual.vertex_attributes["color"]
            normalized = color / np.iinfo(color.dtype).max if color.dtype.kind == "u" else color
            linear[:, :color.shape[1]] *= normalized[mesh.faces].mean(axis=1)
        if mat.baseColorTexture is not None and visual.uv is not None:
            uv = visual.uv[mesh.faces].mean(axis=1)
            image = np.asarray(mat.baseColorTexture.convert("RGBA"))
            h, w = image.shape[:2]
            x = np.floor(uv[:, 0] * w).astype(int) % w
            y = np.floor((1 - uv[:, 1]) * h).astype(int) % h
            pixels = image[y, x] / 255
            srgb = pixels[:, :3]
            linear[:, :3] *= np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
            linear[:, 3] *= pixels[:, 3]
        if mat.alphaMode == "MASK":
            cutoff = mat.alphaCutoff if mat.alphaCutoff is not None else .5
            linear[:, 3] = linear[:, 3] >= cutoff
        elif mat.alphaMode != "BLEND":
            linear[:, 3] = 1
    else:
        linear[:, :3] = 1
    rgb = linear[:, :3]
    linear[:, :3] = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    return np.rint(np.clip(linear, 0, 1) * 255).astype(np.uint8)


def wedge(corner, peak, toe, thickness, color):
    # Roblox's high edge is at local +Z. The right angle is at local -Y,+Z.
    vertical, depth = peak - corner, corner - toe
    h, d = np.linalg.norm(vertical), np.linalg.norm(depth)
    if min(h, d) < .001:
        return None
    back = depth / d
    right = unit(np.cross(vertical, back))
    up = np.cross(back, right)
    return Solid("WedgePart", (peak + toe) / 2, np.column_stack((right, up, back)),
                 (thickness, h, d), color)


def surface_parts(triangles, colors, thickness, counts):
    right_halves = defaultdict(list)
    pending = list(zip(triangles, colors))
    while pending:
        tri, rgba = pending.pop()
        counts["triangles processed"] += 1
        if rgba[3] == 0:
            counts["transparent triangles"] += 1
            continue
        # a is opposite the longest side. Bisect long edges until all parts fit Studio.
        lengths = np.linalg.norm(np.roll(tri, -1, axis=0) - tri, axis=1)
        i = int(lengths.argmax())
        b, c, a = np.roll(tri, -i, axis=0)
        longest = lengths[i]
        if longest > 2048:
            middle = (b + c) / 2
            pending.extend([(np.array([a, b, middle]), rgba), (np.array([a, middle, c]), rgba)])
            continue
        if longest < .001 or np.linalg.norm(np.cross(a - b, c - b)) / longest < .001:
            counts["subminimum triangles"] += 1
            continue
        color = tuple(map(int, rgba))
        if abs(np.dot(b-a, c-a)) <= 1e-7 * np.linalg.norm(b-a) * np.linalg.norm(c-a):
            diagonal = tuple(sorted((tuple(b), tuple(c))))
            key = (diagonal, color)
            halves = right_halves[key]
            match = next((j for j, other in enumerate(halves)
                          if np.linalg.norm(other + a - b - c) < 1e-5), None)
            if match is None:
                halves.append(a)
            else:
                halves.pop(match)
                x, y = unit(b-a), unit(c-a)
                z = unit(np.cross(x, y))
                yield Solid("Part", (b+c)/2, np.column_stack((x, np.cross(z,x), z)),
                            (np.linalg.norm(b-a), np.linalg.norm(c-a), thickness), color)
            continue
        axis = (c-b) / longest
        foot = b + axis * np.dot(a-b, axis)
        for toe in (b, c):
            part = wedge(foot, a, toe, thickness, color)
            if part is not None:
                yield part
            else:
                counts["subminimum slivers"] += 1
    for ((diagonal, color), corners) in right_halves.items():
        b, c = np.asarray(diagonal)
        for a in corners:
            part = wedge(a, b, c, thickness, color)
            if part is not None:
                yield part


def mesh_parts(vertices, mesh, colors, thickness, counts):
    triangles = vertices[mesh.faces]
    panels = surface_parts(triangles, colors, thickness, counts)
    if len(triangles) != 12 or colors[0, 3] != 255 or not np.all(colors == colors[0]):
        yield from panels
        return

    # A closed, single-color cuboid can be edited as one solid block.
    panels = list(panels)
    if len(panels) == 6 and all(p.kind == "Part" for p in panels):
        basis = panels[0].rotation
        points = vertices[mesh.faces.ravel()] @ basis
        lo, hi = points.min(axis=0), points.max(axis=0)
        size = hi - lo
        center = (lo + hi) / 2
        if np.all(size >= .001) and np.all(size <= 2048):
            sides = set()
            for panel in panels:
                normal = panel.rotation[:, 2] @ basis
                axis = int(np.abs(normal).argmax())
                offset = panel.center @ basis - center
                sign = 1 if offset[axis] >= 0 else -1
                expected = np.eye(3)[axis] * sign * size[axis] / 2
                face_size = np.delete(size, axis)
                if (abs(normal[axis]) < 1 - 1e-8
                        or not np.allclose(offset, expected, rtol=0, atol=1e-5)
                        or not np.allclose(sorted(panel.size[:2]), sorted(face_size), rtol=1e-7, atol=1e-5)):
                    break
                sides.add((axis, sign))
            if len(sides) == 6:
                yield Solid("Part", basis @ center, basis, tuple(size), panels[0].rgba)
                return
    yield from panels


def coordinates(tags, values):
    return "".join(f"<{tag}>{v:.10g}</{tag}>" for tag, v in zip(tags, values, strict=True))


def frame(name, center, rotation):
    axes = [f"R{i}{j}" for i in range(3) for j in range(3)]
    return (f'<CoordinateFrame name="{name}">' + coordinates("XYZ", center)
            + coordinates(axes, rotation.ravel()) + "</CoordinateFrame>")


def write_part(stream, part):
    r, g, b, alpha = part.rgba
    rgb = (255 << 24) | (r << 16) | (g << 8) | b
    stream.write(f'<Item class="{part.kind}"><Properties><bool name="Anchored">true</bool>'
                 f'<Color3uint8 name="Color3uint8">{rgb}</Color3uint8>'
                 f'<float name="Transparency">{1-alpha/255:.6g}</float>'
                 '<token name="Material">272</token><token name="TopSurface">0</token>'
                 '<token name="BottomSurface">0</token><Vector3 name="size">'
                 + coordinates("XYZ", part.size) + '</Vector3>'
                 + frame("CFrame", part.center, part.rotation) + '</Properties></Item>\n')


def convert(source, output, *, meters_per_stud=METERS_PER_STUD, thickness=.05):
    if source.suffix.lower() != ".glb" or output.suffix.lower() not in {".rbxlx", ".rbxmx"}:
        raise ValueError("Expected a .glb input and a .rbxlx place or .rbxmx model output")
    if not np.isfinite(meters_per_stud) or meters_per_stud <= 0 or not .001 <= thickness <= 2048:
        raise ValueError("Scale must be positive and finite; thickness must be 0.001–2048 studs")
    scene = trimesh.load_scene(source, process=False, allow_remote=False)
    nodes = sorted(scene.graph.nodes_geometry)
    place = output.suffix.lower() == ".rbxlx"
    counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False)
    try:
        with temp as out:
            out.write('<roblox version="4">\n')
            if place:
                out.write('<Item class="Workspace"><Properties><Ref name="CurrentCamera">Camera1</Ref></Properties>')
            out.write(f'<Item class="Model"><Properties><string name="Name">{escape(source.stem)}</string></Properties>')
            for name in nodes:
                transform, geom = scene.graph[name]
                mesh = scene.geometry[geom]
                if not isinstance(mesh, trimesh.Trimesh):
                    raise ValueError(f"{name} is not a triangle mesh")
                vertices = trimesh.transform_points(mesh.vertices, transform) / meters_per_stud
                if not np.isfinite(vertices).all():
                    raise ValueError(f"{name} has nonfinite vertices")
                out.write(f'<Item class="Model"><Properties><string name="Name">{escape(name)}</string></Properties>')
                counts["input triangles"] += len(mesh.faces)
                for part in mesh_parts(vertices, mesh, face_colors(mesh), thickness, counts):
                    write_part(out, part)
                    counts[part.kind] += 1
                out.write('</Item>')
            if counts["Part"] + counts["WedgePart"] == 0:
                raise ValueError("No visible triangles of representable size")
            out.write('</Item>')
            if place:
                bounds = scene.bounds / meters_per_stud
                center = bounds.mean(axis=0)
                back = unit(np.array([.75, .85, 1.0]))
                right = unit(np.cross([0, 1, 0], back))
                rotation = np.column_stack((right, np.cross(back,right), back))
                eye = center + back * max(6, np.linalg.norm(bounds[1]-bounds[0]) * 1.05)
                out.write('<Item class="Camera" referent="Camera1"><Properties>'
                          + frame("CFrame", eye, rotation) + frame("Focus", center, rotation)
                          + '</Properties></Item></Item>')
            out.write('</roblox>\n')
        Path(temp.name).replace(output)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--meters-per-stud", type=float, default=METERS_PER_STUD)
    parser.add_argument("--thickness", type=float, default=.05, help="Surface thickness in studs")
    args = parser.parse_args()
    try:
        counts = convert(args.source, args.output, meters_per_stud=args.meters_per_stud, thickness=args.thickness)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"{args.output}: " + ", ".join(f"{v:,} {k}" for k,v in counts.items() if k != "triangles processed"))


if __name__ == "__main__":
    main()
