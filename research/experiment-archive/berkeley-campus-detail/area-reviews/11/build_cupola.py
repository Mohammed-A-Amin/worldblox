"""Build and reopen the photo-derived replacement for OSM w1248812994."""
from hashlib import sha256
import json

import numpy as np
import trimesh

from inspect_area import OUT, read
from worldblox.grid import Grid

PHOTO = "chemistry-plaza-reference.jpg"
DETAIL = "cupola-reference.jpg"
PROFILE = [(0., 1.), (.22, .91), (.42, .74), (.63, .48), (.83, .23), (1., .09)]


def box(extents, xyz):
    result = trimesh.creation.box(extents)
    result.apply_translation(xyz)
    return result


def sloped_member(start, end, width):
    start, end = map(np.asarray, (start, end))
    line = end - start
    result = box([width, width, np.linalg.norm(line)], [0, 0, 0])
    result.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], line))
    result.apply_translation((start + end) / 2)
    return result


def roof(width, depth, eave, rise):
    vertices = []
    for fraction, inset in PROFILE:
        vertices.extend((a*width*inset/2, eave+rise*fraction, b*depth*inset/2)
                        for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1)))
    faces = [(0, 2, 1), (0, 3, 2)]
    for lower in range(0, len(vertices)-4, 4):
        for j in range(4):
            a, b = lower+j, lower+(j+1)%4
            faces.extend(((a, b, b+4), (a, b+4, a+4)))
    top = len(vertices)-4
    faces.extend(((top, top+1, top+2), (top, top+2, top+3)))
    result = trimesh.Trimesh(vertices, faces, process=False)
    result.fix_normals()
    return result


def pointed_panel(x, y, z, width, height):
    outline = [(-.5, 0), (.5, 0), (.5, .65), (.37, .8), (0, 1), (-.37, .8), (-.5, .65)]
    front = np.array([[x + px*width, y + py*height, z] for px, py in outline])
    count = len(front)
    vertices = np.vstack((front, front + [0, 0, .028]))
    faces = [(0, j+1, j) for j in range(1, count-1)]
    faces += [(count, count+j, count+j+1) for j in range(1, count-1)]
    for j in range(count):
        k = (j+1) % count
        faces += [(j, k, k+count), (j, k+count, j+count)]
    result = trimesh.Trimesh(vertices, faces, process=False)
    result.fix_normals()
    return result


def transform_and_anchor(readback):
    manifest = read(OUT.parents[2] / "berkeley-native-p516/Rebuilt/geometry/manifest.json")
    grid = Grid(manifest["bounds_wsen"])
    corners = np.array([grid.project(lon, lat) for lon, lat in [
        (-122.2561344, 37.8727164), (-122.2561255, 37.8726927),
        (-122.2560935, 37.8727002), (-122.2561023, 37.8727238)]])
    along = corners[2] - corners[1]
    width = np.linalg.norm(along)
    depth = np.linalg.norm(corners[1]-corners[0])
    east, south = along/width
    center = corners.mean(axis=0)
    terrain = float(readback["ground"])
    host = float(readback["host_top"])
    # A plausible host surface can seat the stand. A discrepant host roof needs separate review.
    seat = host if np.isfinite(host) and .3 < host - terrain < 3.0 else terrain
    transform = np.array([[east, 0, -south, center[0]], [0, 1, 0, seat],
                          [south, 0, east, center[1]], [0, 0, 0, 1]])
    return width, depth, transform, terrain, host


def main():
    baseline = np.load(OUT / "cupola-p516.npz")
    width, depth, transform, terrain, host = transform_and_anchor(baseline)
    colors = dict(roof=[43, 50, 54, 255], trim=[63, 45, 32, 255], wall=[151, 123, 92, 255],
                  frame=[196, 172, 133, 255], glazing=[38, 59, 70, 255], framebase=[46, 53, 56, 255],
                  stand=[119, 97, 73, 255], finial=[112, 78, 65, 255])
    parts = {}

    def add(name, part, material):
        part.visual.face_colors = colors[material]
        parts[name] = part

    # Both photographs show two bays per visible face. The far faces repeat the bay layout.
    angle = np.deg2rad(36)
    projected_width = np.cos(angle)*width + np.sin(angle)*depth
    scale = projected_width / 159.0
    deck, sill, eave = (498-470)*scale, (498-449)*scale, (498-392)*scale
    roof_peak, finial_top = (498-300)*scale, (498-251)*scale
    add("support_deck", box([.92*width, sill-deck, .92*depth], [0, (deck+sill)/2, 0]), "framebase")
    for a in (-1, 1):
        for b in (-1, 1):
            start = [a*width*.44, .02, b*depth*.44]
            end = [a*width*.36, deck+.06, b*depth*.36]
            add(f"brace_{a}_{b}", sloped_member(start, end, .11), "stand")
    lower_wall = sill + .065
    height = eave - lower_wall
    add("lantern", box([width*.82, height, depth*.82], [0, lower_wall + height/2, 0]), "wall")
    add("lower_molding", box([width*.90, .095, depth*.90], [0, sill+.06, 0]), "frame")
    add("eave_molding", box([width, .14, depth], [0, eave-.07, 0]), "trim")
    for side in range(4):
        face_width, offset = (width, depth) if side % 2 == 0 else (depth, width)
        rotation = trimesh.transformations.rotation_matrix(side*np.pi/2, [0, 1, 0])
        for bay in (-1, 1):
            x = bay * .19 * face_width
            for material, depth_ratio, size, y in (("frame", .407, 1., lower_wall+.04),
                                                   ("glazing", .418, .80, lower_wall+.12)):
                panel = pointed_panel(x, y, offset*depth_ratio, .29*face_width*size, height*.91*size)
                panel.apply_transform(rotation)
                add(f"{material}_{side}_{bay}", panel, material)
        for col in (-1, 0, 1):
            column = box([.068, height*.96, .085], [col*.385*face_width, lower_wall+height*.48, offset*.425])
            column.apply_transform(rotation)
            add(f"column_{side}_{col}", column, "frame")
    add("profiled_hip_roof", roof(width, depth, eave, roof_peak-eave), "roof")
    for label, lo, hi, radius in (
        ("base", roof_peak-.03, roof_peak+.18, .15),
        ("shaft", roof_peak+.15, finial_top-.24, .055),
        ("terminal", finial_top-.24, finial_top-.09, .105),
        ("tip", finial_top-.09, finial_top, .035)):
        add(f"finial_{label}", sloped_member([0, lo, 0], [0, hi, 0], 2*radius), "finial")

    scene = trimesh.Scene()
    for name, part in parts.items():
        scene.add_geometry(part, geom_name=name, node_name=name)
    output = OUT / "w1248812994-cupola.glb"
    output.write_bytes(scene.export(file_type="glb"))
    checked = trimesh.load_scene(output, process=True)
    assert len(checked.geometry) == len(parts)
    assert all(part.is_watertight and part.is_winding_consistent for part in checked.geometry.values())

    side = np.array([np.cos(angle), 0, np.sin(angle)])
    photo_levels = [0., .22, .42, .63, .83]
    observed = np.array([159, 145, 116, 78, 38]) / 159
    candidate_roof = checked.geometry["profiled_hip_roof"]
    inverse = np.linalg.inv(transform)
    original = trimesh.Trimesh(baseline["vertices"], baseline["faces"], process=False).apply_transform(inverse)

    def section_widths(shape, levels):
        sections = [shape.section(plane_origin=[0, level, 0], plane_normal=[0, 1, 0]) for level in levels]
        return [float(np.ptp(cut.vertices @ side)/projected_width) if cut is not None else 0. for cut in sections]

    # Compare at the same metric heights above the chosen seat using a fixed oblique projection.
    levels = eave + np.array(photo_levels)*(roof_peak-eave) + 1e-5
    before = section_widths(original, levels)
    after = section_widths(candidate_roof, levels)
    mae_before, mae_after = [float(np.mean(abs(np.asarray(result)-observed))) for result in (before, after)]
    shell_eave, shell_top = 109.87713681597468, 111.53136535355571
    original_roof_levels = (shell_eave - transform[1,3]
                            + np.asarray(photo_levels)*(shell_top-shell_eave) + 1e-5)
    original_eave_registered = section_widths(original, original_roof_levels)
    relative_error = float(np.mean(abs(np.asarray(original_eave_registered)-observed)))
    assert mae_after < min(mae_before, relative_error)
    report = dict(feature_id="w1248812994", tile_id="r02_c06",
                  exact_native_node="r02_c06_w1248812994_0_0_0_building",
                  packed_p516_sha256=read(OUT/"p516-readback.json")["place_sha256"],
                  glb_sha256=sha256(output.read_bytes()).hexdigest(),
                  glb_axes="local x and z aligned to OSM footprint edges, y up, metres",
                  matrix_local_to_east_up_south_m=transform.tolist(),
                  assembled_origin_east_up_south_m=read(OUT/"p516-readback.json")["assembled_origin_east_up_south_m"],
                  packed_terrain_m=terrain, giauque_roof_hit_m=host if np.isfinite(host) else None,
                  selected_seat_m=float(transform[1,3]), nominal_footprint_local_m=[width,depth],
                  bounds_p516_east_up_south_m=[baseline["vertices"].min(axis=0).tolist(),baseline["vertices"].max(axis=0).tolist()],
                  height_candidate_above_seat_m=float(checked.bounds[1,1]),
                  nodes=len(parts), faces=sum(len(m.faces) for m in checked.geometry.values()),
                  geometry_gate="All reopened GLB components watertight and winding-consistent.",
                  reference_files_sha256={name:sha256((OUT/name).read_bytes()).hexdigest() for name in (PHOTO,DETAIL)},
                  photo_measurement=dict(eave_to_tip_pixels=[392,251], brace_seat_row_px=498,
                                         eave_width_px=159, low_to_high_roof_rows_px=[392,372,353,334,316],
                                         projection_azimuth_local_deg=36,
                                         sample_heights_east_up_south_m=(levels+transform[1,3]).tolist(),
                                         photo_width_over_eave_width=observed.tolist(),
                                         native_width_at_candidate_absolute_heights=before,
                                         native_width_at_own_normalized_roof_heights=original_eave_registered,
                                         native_mae_at_own_normalized_roof_heights=relative_error,
                                         candidate_width_over_eave_width=after,
                                         native_mae_fraction_of_eave_width=mae_before,
                                         candidate_mae_fraction_of_eave_width=mae_after,
                                         limitation="Same-photo fit at an approximate oblique azimuth. No absolute height survey or held-out silhouette test. The closer photo visually corroborates the front bays and trim."))
    (OUT / "cupola-placement.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"Reopened {len(parts)} parts. Eave-registered photo profile MAE {relative_error:.3f} to {mae_after:.3f} eave widths.")


if __name__ == "__main__":
    main()
