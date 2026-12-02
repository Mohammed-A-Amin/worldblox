"""Report direct observation coverage for each tile in an exported build."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .export import write_json
from .grid import Grid
from .survey import prepare_survey

PANELS = (
    ("direct_ground", "Direct ground returns"),
    ("measured_surface", "Primary surface returns"),
    ("reference_surface", "Independent surface returns"),
    ("elevated_green", "Elevated vegetation proxy"),
)


def _cells(tile, survey):
    west, north, east, south = tile.bounds
    # Centers belong to a single half-open tile on the original 1 m lattice.
    x, z = np.meshgrid(
        np.arange(np.ceil(west - 0.5) + 0.5, east, 1),
        np.arange(np.ceil(north - 0.5) + 0.5, south, 1),
    )
    surface = survey.surface(x, z)
    primary = np.isfinite(surface)
    reference = np.isfinite(survey.reference_surface(x, z))
    nir = survey.nir(x, z)
    counts = {
        "cells": x.size,
        "direct_ground": np.isfinite(survey.observed_ground(x, z)).sum(),
        "measured_surface": primary.sum(),
        "reference_surface": reference.sum(),
        "reference_ground": np.isfinite(survey.reference_ground(x, z)).sum(),
        "paired_surface": np.count_nonzero(primary & reference),
    }
    if nir is not None:
        rgb = survey.color(x, z).astype(float)
        valid = (np.max(rgb, axis=-1) > 0) | (nir > 0)
        red = rgb[..., 0]
        ndvi = (nir - red) / np.maximum(nir + red, 1)
        elevated = surface - survey.ground(x, z) >= 2.0
        counts["four_band_nonzero"] = valid.sum()
        counts["elevated_green"] = np.count_nonzero(valid & elevated & (ndvi >= 0.35))
    return {key: int(value) for key, value in counts.items()}


def observation_report(manifest, survey):
    roofs = defaultdict(Counter)
    for feature in manifest["features"]:
        roofs[feature["owner"]].update(
            piece["roof_method"] for piece in feature["pieces"]
        )
    tiles = []
    total = Counter()
    for tile in survey.grid.tiles():
        counts = _cells(tile, survey)
        total.update(counts)
        tiles.append(
            {
                "id": tile.key,
                "row": tile.row,
                "col": tile.col,
                "cells": counts,
                "roof_pieces_by_method": dict(roofs[tile.key]),
            }
        )
    if {t["id"] for t in tiles} != {t["id"] for t in manifest["tiles"]}:
        raise ValueError("Coverage grid and build tile IDs disagree")
    return {
        "bounds_wsen": manifest["bounds_wsen"],
        "assembly_sha256": manifest["assembly_sha256"],
        "sampling": "Counts of 1 m cell centers inside the selected bounds. Exterior halo excluded.",
        "elevated_green": "Nonzero NAIP RGB/NIR, NDVI >= 0.35, measured surface at least 2 m above modeled ground. A vegetation proxy.",
        "roofs": "Counts of exterior pieces by their build manifest method and unique owner tile.",
        "columns": survey.grid.cols,
        "rows": survey.grid.rows,
        "totals": dict(total),
        "tiles": tiles,
    }


def draw_report(report, title):
    cols, rows = report["columns"], report["rows"]
    cell_w, cell_h = 44, 28
    panel_w, panel_h = cell_w * cols + 46, cell_h * rows + 72
    width, height = panel_w * 2 + 36, panel_h * 2 + 106
    image = Image.new("RGB", (width, height), "#F8FAF8")
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size=14, color="#173A3B", anchor=None):
        draw.text((x, y), value, fill=color, font=fonts[size], anchor=anchor)

    fonts = {s: ImageFont.load_default(size=s) for s in (12, 14, 17, 25)}
    label(20, 10, title + " | survey coverage", 25)
    label(
        20,
        46,
        "Percent of 1 m cells in each tile. Rows run north to south; columns run west to east.",
        14,
    )
    for index, (key, caption) in enumerate(PANELS):
        left = 20 + (index % 2) * panel_w
        top = 82 + (index // 2) * panel_h
        label(left, top - 7, caption, 17)
        for col in range(cols):
            label(
                left + 27 + (col + 0.5) * cell_w, top + 25, f"{col:02}", 12, anchor="mm"
            )
        for t in report["tiles"]:
            r, c = t["row"], t["col"]
            x, y = left + 27 + c * cell_w, top + 36 + r * cell_h
            if c == 0:
                label(left + 10, y + 0.5 * cell_h, f"{r:02}", 12, anchor="mm")
            count = t["cells"].get(key)
            if count is None or not t["cells"]["cells"]:
                fill, value, ink = "#EEEDEE", "—", "#424547"
            else:
                frac = count / t["cells"]["cells"]
                fill = tuple(
                    round((1 - frac) * a + frac * b)
                    for a, b in zip((232, 244, 237), (24, 93, 91))
                )
                ink = "white" if frac > 0.59 else "#143A3C"
                value = f"{100 * frac:.0f}"
            draw.rectangle((x, y, x + cell_w - 2, y + cell_h - 2), fill=fill)
            label(x + 0.5 * cell_w, y + 0.5 * cell_h, value, 14, ink, "mm")
    label(
        20,
        height - 29,
        "Vegetation proxy uses NDVI of at least 0.35 and height above ground of at least 2 m. Exact counts are in coverage.json.",
        12,
    )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/worldblox"))
    args = parser.parse_args()
    manifest = json.loads((args.directory / "manifest.json").read_text())
    expected = json.loads((args.directory / "sources.json").read_text())["survey"]
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    survey = prepare_survey(grid, args.cache, source="global" if "snapshot_sha256" in expected else "auto")
    if survey.provenance != expected:
        raise ValueError("Survey snapshot differs from the exported build")
    report = observation_report(manifest, survey)
    write_json(args.directory / "coverage.json", report)
    draw_report(report, args.directory.name.title()).save(
        args.directory / "coverage.png"
    )
    print(
        f"{len(report['tiles'])} tiles; {report['totals']['cells']:,} native cell centers"
    )


if __name__ == "__main__":
    main()
