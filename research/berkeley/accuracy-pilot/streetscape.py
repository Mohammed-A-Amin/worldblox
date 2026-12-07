"""Photo-free sidewalk, ground finish, and facade composition rules."""

from dataclasses import replace

import numpy as np
import shapely
from shapely import STRtree

from worldblox.mapdata import Feature, _measure


PEDESTRIAN = {"footway", "pedestrian", "path", "steps", "cycleway"}
PAVED = {"asphalt", "concrete", "pavers", "brick", "gravel"}
GROUND_COLORS = {
    "grass": (115, 137, 95), "water": (67, 106, 120),
    "asphalt": (103, 102, 98), "concrete": (165, 159, 145),
    "pavers": (160, 143, 128), "brick": (153, 124, 106), "gravel": (149, 138, 122),
}


def tagged_sidewalks(scenery, buildings):
    """Fit only mapped side tags and yield to existing geometry and buildings."""
    occupancy = [p for _, p, _ in buildings]
    occupancy.extend(f.geometry for f in scenery.features
                     if f.kind in {"road", "steps", "bridge", "wall", "waterway"}
                     or f.kind == "area" and f.material in PAVED | {"water"})
    index = STRtree(occupancy)
    settled = []
    sources = set()
    for road in sorted(scenery.features, key=lambda f: f.id):
        tags = road.tags
        if (road.kind != "road" or road.centerline is None or tags.get("highway") in PEDESTRIAN
                or tags.get("layer", "0") != "0" or tags.get("level", "0") != "0"):
            continue
        line = road.centerline
        if line.length < 5.:
            continue
        half = road.geometry.area / (2 * line.length)
        for side, sign in (("right", 1), ("left", -1)):
            setting = tags.get("sidewalk:" + side)
            if setting != "yes" and (setting is not None or tags.get("sidewalk") not in {"both", side}):
                continue
            width = min(3., max(1.1, _measure(tags.get(f"sidewalk:{side}:width"), 1.65)))
            stroke = line.buffer(sign * (half + width + .08), single_sided=True)
            inner = line.buffer(sign * (half + .08), single_sided=True)
            stroke = stroke.difference(inner).intersection(scenery.bounds)
            obstacles = [occupancy[i] for i in index.query(stroke, predicate="intersects")]
            obstacles.extend(f.geometry for f in settled if f.geometry.intersects(stroke))
            stroke = stroke.difference(shapely.union_all(obstacles))
            pieces = [p for p in shapely.get_parts(stroke) if p.geom_type == "Polygon" and p.area >= 2.5]
            if pieces:
                settled.append(Feature(f"{road.id}-sidewalk-{side}", "area", "concrete",
                                       shapely.union_all(pieces), {"inferred_from": road.id, "side": side}))
                sources.add(road.id)
    next_features = [*scenery.features, *settled]
    report = dict(road_segments=len(sources), sidewalks=len(settled),
                  added_surface_area_m2=round(sum(f.geometry.area for f in settled), 3))
    return replace(scenery, features=next_features, index=STRtree([f.geometry for f in next_features])), report


class StreetscapeGround:
    """Blend coarse land classes underneath the edges of mapped surfaces."""

    def __init__(self, survey, scenery):
        self.survey = survey
        self.coarse = callable(getattr(survey, "landcover", None))
        layers = {}
        for f in scenery.features:
            if (f.kind in {"area", "grove", "road", "steps"} and f.material in GROUND_COLORS
                    and f.tags.get("layer", "0") == "0" and f.tags.get("level", "0") == "0"):
                layers.setdefault(f.material, []).append(f.geometry)
        # Mapped hard surfaces win over vegetation in the underlying terrain texture.
        self.layers = [(shapely.union_all(layers[k]), GROUND_COLORS[k])
                       for k in GROUND_COLORS if k in layers]
        self.provenance = {**survey.provenance, "streetscape_finish": "mapped surfaces over blended land cover"}

    def __getattr__(self, name):
        return getattr(self.survey, name)

    def terrain_color(self, x, z):
        sampler = self.survey.terrain_color
        if self.coarse:
            rgb = .36 * sampler(x, z)
            for dx, dz in ((6, 0), (-6, 0), (0, 6), (0, -6)):
                rgb += .16 * sampler(x + dx, z + dz)
        else:
            rgb = sampler(x, z).astype(float)
        grain = 1.1 * np.sin(4.1*x + 6.3*z)
        for polygon, color in self.layers:
            region = shapely.intersects_xy(polygon, x, z)
            rgb[region] = color + grain[region, None]
        return np.rint(rgb).clip(0, 255).astype(np.uint8)


def cadence(profile, role, style):
    """Compose broad retail bases, grouped academic bays, and sparser rear elevations."""
    if role == "rear":
        return (1.38, .86, .83, "even")
    if profile in {"modern_grid", "concrete_fins", "street_retail"}:
        return (1.13, 1.15, 1.0, "paired")
    if profile in {"classical_masonry", "arched_masonry"}:
        return (1.0, .96, 1.08, "centered")
    if profile in {"wood_residential", "residential_bays", "brick_residential"}:
        return (1.14, .89, .94, style["rhythm"])
    return (1.0, 1.0, 1.0, style["rhythm"])
