"""Measure the front elevation and export opaque exterior relief in campus meters."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import trimesh

OUT = Path(__file__).parent
REFINED = OUT.parents[1] / "refined"
DOE = "r21101411-e0003"
STARR = "w24024349-e0002"
SOURCE_SIZE = (4344, 2894)
PICK_SIZE = (1300, 866)
DOE_DAC = "https://dac.berkeley.edu/node/1710"
STARR_DAC = "https://dac.berkeley.edu/node/2027"
ODAC = ("https://odac.berkeley.edu/sites/default/files/styles/"
        "openberkeley_widgets_spotlight_full/public/buildings-1_0/buildings-1/")
RECTANGLES = {
    "upper-window-E1": (130, 414, 181, 517),
    "upper-window-E2": (213, 413, 264, 517),
    "upper-window-E3": (295, 413, 347, 517),
    "upper-window-E4": (378, 412, 429, 517),
    "upper-window-E5": (460, 412, 512, 516),
    "upper-window-W1": (790, 412, 842, 516),
    "upper-window-W2": (872, 412, 923, 516),
    "upper-window-W3": (954, 412, 1006, 516),
    "upper-window-W4": (1036, 411, 1088, 516),
    "upper-window-W5": (1118, 411, 1169, 515),
    "lower-window-E1": (130, 588, 171, 638),
    "lower-window-E2": (214, 587, 255, 637),
    "lower-window-E5": (464, 585, 505, 636),
    "lower-window-W1": (798, 585, 840, 635),
    "lower-window-W2": (881, 584, 923, 635),
    "lower-window-W4": (1048, 584, 1089, 634),
    "lower-window-W5": (1130, 584, 1172, 633),
    "portal-opening": (623, 556, 680, 662),
    "portal-east-sidelight": (590, 585, 606, 651),
    "portal-west-sidelight": (697, 584, 713, 651),
    "portal-east-stone-jamb": (609, 556, 623, 662),
    "portal-west-stone-jamb": (680, 556, 694, 662),
    "portal-stone-lintel": (610, 531, 694, 556),
    "portal-cornice": (601, 519, 701, 531),
}
DOE_PIXELS = {
    "east-upper-wall-corner": [(41, 351)],
    "west-upper-wall-corner": [(1256, 351)],
    "portal-threshold-holdout": [(652, 661)],
    "east-wall-break-holdout": [(46, 578)],
    "west-wall-break-holdout": [(1255, 576)],
    "central-upper-window-partly-hidden": [(583, 412), (721, 412), (722, 517), (584, 517)],
    "lower-window-E3-partly-hidden": [(297, 586), (340, 586), (339, 620)],
    "lower-window-E4-partly-hidden": [(380, 586), (421, 586), (421, 635)],
    "lower-window-W3-partly-hidden": [(963, 584), (1006, 584), (1004, 623)],
    "east-column-shaft-example": [(106, 421), (123, 420), (128, 553), (104, 554)],
    "inscription-frieze": [(523, 372), (773, 369), (773, 390), (523, 391)],
}
CLOSE_PICKS = {
    "doe-north-entry-uc.jpg": {
        "portal-top-jamb-left": [(451, 162)], "portal-top-jamb-right": [(680, 159)],
        "east-sidelight-center": [(348, 390)], "west-sidelight-center": [(779, 390)],
        "panel-and-lantern": [(455, 164), (676, 164), (676, 255), (458, 258)],
    },
    "starr-east-upper-uc.jpg": {
        "door-bank-left-jamb": [(503, 132), (505, 383)],
        "door-bank-right-jamb": [(594, 61), (596, 421)],
        "next-glazing-mullion": [(652, 24), (667, 464)],
        "glazed-canopy-outer-edge": [(237, 0), (253, 108), (469, 92)],
    },
    "starr-east-lower-uc.jpg": {
        "glazing-outer-left-jamb": [(144, 43), (151, 503)],
        "glazing-outer-right-jamb": [(500, 157), (510, 428)],
        "glass-rail-top": [(591, 0), (807, 109)],
        "solid-soffit-edge": [(542, 107), (842, 204)],
    },
}


def source_pixels(points):
    return [[round(x * SOURCE_SIZE[0] / PICK_SIZE[0]), round(y * SOURCE_SIZE[1] / PICK_SIZE[1])]
            for x, y in points]


def corners(rectangle):
    left, top, right, bottom = rectangle
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def terrain_at(edge, station, outset):
    tile = np.load(REFINED / "Rebuilt/geometry/terrain/r02_c04.npy")
    x, z = np.array(edge["start"]) + station * np.array(edge["axis"]) + outset * np.array(edge["outward"])
    col, row = (x - 573.44) / 4.48, (z - 286.72) / 4.48
    i, j = int(col), int(row)
    weights = np.outer([1 - row % 1, row % 1], [1 - col % 1, col % 1])
    return float(np.sum(tile[j:j+2, i:i+2] * weights))


def photo(file, page, image_url, credit, captured, license_url, expected_size, visibility):
    path = OUT / file
    with Image.open(path) as image:
        assert image.size == expected_size
        exif_datetime = image.getexif().get(306)
    return {
        "file": file, "page": page, "image_url": image_url, "credit": credit,
        "captured": captured, "license_url": license_url, "dimensions_px": list(expected_size),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "visibility": visibility,
        "exif_datetime": exif_datetime,
        "date_basis": "Commons capture date confirmed by EXIF DateTimeOriginal" if captured
        else "EXIF DateTime only; source page and DateTimeOriginal do not establish capture date",
        "local_file_changes": "none; exact downloadable Commons original or UC Berkeley served rendition",
    }


def draw_marks(name, picks, colors):
    with Image.open(OUT / name) as original:
        image = original.convert("RGB")
    ratio = min(1, 1600 / image.width)
    if ratio < 1:
        image = image.resize((round(image.width * ratio), round(image.height * ratio)))
    draw = ImageDraw.Draw(image)
    index = {}
    for i, (label, points) in enumerate(picks.items(), 1):
        coords = [(round(x * ratio), round(y * ratio)) for x, y in points]
        assert all(0 <= x < image.width and 0 <= y < image.height for x, y in coords)
        color = colors.get(label, "#53ffcb")
        if len(coords) > 1:
            draw.line(coords + (coords[:1] if len(coords) == 4 else []), fill=color, width=2)
        for x, y in coords:
            draw.line((x - 4, y, x + 4, y), fill=color)
            draw.line((x, y - 4, x, y + 4), fill=color)
        x, y = coords[0]
        draw.text((x + 4, max(y - 14, 0)), str(i), fill=color, stroke_width=1, stroke_fill="black")
        index[str(i)] = label
    path = Path(name).stem + "-marks.png"
    image.save(OUT / path)
    return {"file": path, "labels": index}


def main():
    native = json.loads((OUT / "native-controls.json").read_text())
    doe = native[DOE]
    edge = doe["edge"]
    collision = doe["native"]["Collision-r02_c04_r21101411_0_0_0_building"]
    shell_top = sorted(p for p in collision["station_elevation_outward_m"] if p[1] > 100)
    shell_stations, shell_elevations, shell_outset = np.array(shell_top).T
    east, west = [source_pixels(DOE_PIXELS[k])[0] for k in ("east-upper-wall-corner", "west-upper-wall-corner")]
    scale = edge["length_m"] / (west[0] - east[0])

    def metric(pixel):
        x, y = pixel
        fraction = (west[0] - x) / (west[0] - east[0])
        eave_y = west[1] + fraction * (east[1] - west[1])
        elevation = shell_elevations[0] + fraction * (shell_elevations[-1] - shell_elevations[0])
        return fraction * edge["length_m"], elevation - (y - eave_y) * scale

    threshold_s, threshold_y = metric(source_pixels(DOE_PIXELS["portal-threshold-holdout"])[0])
    approach = [terrain_at(edge, threshold_s, depth) for depth in (1., 2., 4.)]
    threshold_residual = threshold_y - float(np.median(approach))
    holdout_break = [metric(p)[0] for name in ("east-wall-break-holdout", "west-wall-break-holdout")
                     for p in source_pixels(DOE_PIXELS[name])]
    close_ratio = (779 - 348) / (680 - 451)
    long_ratio = ((697 + 713) / 2 - (590 + 606) / 2) / (680 - 623)
    assert abs(threshold_residual) < .5
    assert max(abs(holdout_break[0] - edge["length_m"]), abs(holdout_break[1])) < .4
    assert abs(close_ratio - long_ratio) < .12
    assert max(shell_outset) < .12

    photos = [
        photo("doe-north-2018.jpg", "https://commons.wikimedia.org/wiki/File:Doe_Library,_main_facade,_July_2018.jpg",
              "https://upload.wikimedia.org/wikipedia/commons/9/9a/Doe_Library%2C_main_facade%2C_July_2018.jpg",
              "Louis H. G. / Wikimedia Commons", "2018-07-13", "https://creativecommons.org/licenses/by-sa/4.0/",
              SOURCE_SIZE, "Ground view from Memorial Glade; front elevation, with lower openings partly blocked by stair structures."),
        photo("doe-north-entry-uc.jpg", DOE_DAC, ODAC + "Doe-Entrance.jpg?itok=Z9IO5Ig8",
              "UC Berkeley Disability Access & Compliance; photographer unlisted", None, None, (1140, 560),
              "North main portal jamb ornament, door head panel, lantern and sidelights; threshold cropped."),
        photo("starr-east-upper-uc.jpg", STARR_DAC, ODAC + "East-Asian-Library-Entrance-Upper.jpg?itok=SijCtCMa",
              "UC Berkeley Disability Access & Compliance; photographer unlisted", None, None, (1140, 560),
              "Upper east entry. Oblique along bridge beside the glazed canopy and metal-framed wall; Doe across the Glade confirms view direction."),
        photo("starr-east-lower-uc.jpg", STARR_DAC, ODAC + "East-Asian-Library-Entrance-Lower-1.jpg?itok=sliKbxuT",
              "UC Berkeley Disability Access & Compliance; photographer unlisted", None, None, (1140, 560),
              "Lower east entry. Oblique under the upper access deck; dark framed panes and concrete soffit visible."),
    ]
    master_picks = {name: source_pixels(points) for name, points in DOE_PIXELS.items()}
    manifest = json.loads((REFINED / "Rebuilt/geometry/manifest.json").read_text())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scene = trimesh.Scene()
    features = []
    for name, rect in RECTANGLES.items():
        pixels = source_pixels(corners(rect))
        master_picks[name] = pixels
        local = np.array([metric(point) for point in pixels])
        # Preserve the measured elevation outline. Detail thickness is a rendering choice.
        trim = "stone" in name or name.endswith("cornice")
        face_offset = .045 if trim else .018
        vertices = []
        for relief in (face_offset, -.035):
            for station, elevation in local:
                depth = float(np.interp(station, shell_stations, shell_outset)) + relief
                x, z = np.array(edge["start"]) + station * np.array(edge["axis"]) + depth * np.array(edge["outward"])
                vertices.append([x, elevation, z])
        faces = [[0,1,2],[0,2,3],[4,6,5],[4,7,6]]
        for i in range(4):
            j = (i + 1) % 4
            faces.extend([[i, i+4, j+4], [i, j+4, j]])
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        mesh.fix_normals()
        assert mesh.is_watertight and mesh.volume > 0 and np.all(mesh.area_faces > 0)
        rgba = (168, 165, 151, 255) if trim else (34, 37, 36, 255)
        mesh.visual.face_colors = rgba
        assert local[:, 0].min() > 0 and local[:, 0].max() < edge["length_m"]
        assert local[:, 1].min() > 86.9671 and local[:, 1].max() < 107.7543
        scene.add_geometry(mesh.apply_translation(-origin), node_name=name, geom_name=name)
        features.append({"name": name, "source_polygon_px": pixels,
                         "station_and_elevation_m": local.round(3).tolist(), "front_shell_offset_m": face_offset})
    patch = OUT / "doe-north-exterior.glb"
    patch.write_bytes(scene.export(file_type="glb"))
    saved = trimesh.load(patch, force="scene")
    assert len(saved.geometry) == len(features)
    assert np.allclose(saved.bounds, scene.bounds, atol=.0001)
    assert all(mesh.is_watertight and mesh.volume > 0 and len(mesh.faces) == 12 for mesh in saved.geometry.values())
    assert all(np.all(mesh.visual.vertex_colors[:, 3] == 255) for mesh in saved.geometry.values())

    for feature in features:
        mesh = saved.geometry[feature["name"]]
        absolute = mesh.vertices + origin
        delta = absolute[:, [0, 2]] - edge["start"]
        stations = delta @ edge["axis"]
        offsets = delta @ edge["outward"] - np.interp(stations, shell_stations, shell_outset)
        assert np.allclose(np.sort(offsets), [-.035] * 4 + [feature["front_shell_offset_m"]] * 4, atol=.0001)
        low, high = sorted((stations.min(), stations.max()))
        inside = shell_stations[(shell_stations > low) & (shell_stations < high)]
        if len(inside):
            depth = np.interp(inside, shell_stations, shell_outset)
            chord = np.interp(inside, [low, high], np.interp([low, high], shell_stations, shell_outset))
            assert np.max(np.abs(depth - chord)) < .018

    annotations = [draw_marks(photos[0]["file"], master_picks, {
        name: "#ffbd44" for name in DOE_PIXELS
    })] + [draw_marks(name, picks, {}) for name, picks in CLOSE_PICKS.items()]
    result = {
        "area_id": "32",
        "covered_ids": ["r21101411", "w24024349"],
        "tile_ids": ["r02_c04", "r01_c04"],
        "status": "local_doe_patch_verified_starr_photo_only",
        "photos": photos,
        "pixel_convention": "Top-left origin in source JPEG pixels, x right/y down. Doe full-elevation landmarks were hand picked in proportional 1300x866 preview and scaled to original pixels. Precision about 7–14 source pixels at soft or shadowed boundaries. Polygons for clear openings are bounding picks.",
        "landmarks_px": {photos[0]["file"]: master_picks, **CLOSE_PICKS},
        "annotation_previews": annotations,
        "annotation_credit": "All marked previews are resized or annotated copies of the credited JPEGs. The annotated Commons image uses CC BY-SA 4.0.",
        "references": {"Doe accessibility": DOE_DAC, "Starr accessibility": STARR_DAC,
                       "Starr architect": "https://twbta.com/work/academic/c-v-starr-east-asian-library/",
                       "Starr east screen and facade": "https://www.architecturalrecord.com/articles/8139-c-v-starr-east-asian-library",
                       "Doe floor diagram": "https://www.lib.berkeley.edu/sites/default/files/doe_2.pdf",
                       "Starr Commons candidate excluded for elevated viewpoint": "https://commons.wikimedia.org/wiki/File:9418_Starr_East_(28166341425).jpg"},
        "doe": {
            "edge_id": DOE,
            "orientation": "North-facing outward azimuth 343.67 degrees true in local east/south frame; east appears left.",
            "metrics": {
                "controls": ["Apparent upper stone-wall endpoints, corresponding to the 69.2682 m packed north wall span.",
                             "Packed collision eave endpoint elevations around 107.7543 m set the vertical datum.",
                             "Single-view near-frontal model shares horizontal scale with vertical. Features on recessed or projecting planes inherit this approximation."],
                "native_evidence": ["build/wall-observability/edges.json", "native-controls.json"],
                "native_independent_plane": "no_independent_plane",
                "source_scale_m_per_px": scale,
                "holdouts": {
                    "threshold_elevation_m": threshold_y, "threshold_station_m": threshold_s,
                    "terrain_outsets_m": [1, 2, 4], "terrain_elevations_m": approach,
                    "threshold_minus_terrain_median_m": threshold_residual,
                    "terrain_context": "Withheld packed terrain, 4.48 m post spacing; coarse consistency check, not a surveyed sill.",
                    "base_corner_station_errors_m": [holdout_break[0] - edge["length_m"], holdout_break[1]],
                    "base_corner_context": "Same image, separately picked at lower stone course; checks scale drift and is not independent metric ground truth.",
                    "sidelight_center_spacing_over_portal_width": {"2018_main": long_ratio, "uc_close_view": close_ratio,
                                                                  "absolute_difference": abs(close_ratio - long_ratio)},
                },
            },
            "observed_unmeshed": ["Central upper window is screened by projecting paired shafts.",
                                  "Three lower sills are partially hidden by forecourt roof and shadows.",
                                  "Column shaft profiles, capitals, inscription, dentils, entry panel ornament, lantern and vestibule-door layout are visible but excluded."],
            "mesh": {"file": patch.name, "coordinates": "Worldblox campus east/up/south meters relative to assembled origin",
                     "assembled_origin_east_up_south_m": origin.tolist(),
                     "meters_per_stud": manifest["meters_per_stud"],
                     "deployment": "Optional additive exterior preview. Existing generated grooves and openings may require a separate replacement of the visual wall finish before integration.",
                     "surface": "Opaque dark backing on photo-sized opening outlines. Wall and collision shell remain closed; no photos used as textures.",
                     "inferred": "Opaque face colors and relief thickness; no inferred geometry for occluded bays or real recess depth.",
                     "bounds_m": saved.bounds.tolist(), "pieces": len(saved.geometry), "triangles": 12 * len(saved.geometry),
                     "features": features},
        },
        "starr": {
            "edge_id": STARR,
            "orientation": "East-facing outward azimuth 73.77 degrees true in local east/south frame; the south wall faces Memorial Glade.",
            "native_independent_plane": "no_independent_plane",
            "native_evidence": "native-controls.json",
            "observed": ["Upper glazed canopy, framed doors, glazed panels and bridge rail.",
                         "Lower dark framed glass and doors below a solid soffit, beside stairs and stone-clad supports."],
            "measurement_limits": "Oblique photographs lack shared wall corners or known coplanar dimensions at the two thresholds. Packed bands around 103.25–103.74 m are nearby candidates only; their correspondence to the upper canopy was not verified. Architectural Record’s nominal 21-foot screen height cannot calibrate the cropped entry photos on a different plane.",
            "holdout": "Upper and lower views corroborate two levels; no numeric reprojection holdout or independent plane for the entry.",
            "mesh": None,
        },
        "scores": None,
        "verification": {"glb_pieces": len(saved.geometry), "watertight_positive_volume": True,
                         "all_vertex_colors_opaque": True, "bounds_roundtrip_tolerance_m": .0001, "serialized_shell_offset_tolerance_m": .0001},
    }
    (OUT / "review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"controls": result["doe"]["metrics"], "mesh": result["verification"]}, indent=2))


if __name__ == "__main__":
    main()
