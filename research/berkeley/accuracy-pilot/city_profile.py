"""City facade priors for the shared photo-free architecture compiler."""

from dataclasses import dataclass
from hashlib import sha256
import json

from shapely import box

from campus_catalog import FAMILIES
from jev_building_use import JevBuildingUse, building_state
from worldblox.architectural_materials import PERIOD_M, ROOF_ROLES, authored_wall_role
from worldblox.grid import Grid


AUXILIARY = frozenset({"carport", "roof", "shed", "garage", "garages", "container"})
USES = {
    "retail": {"retail", "commercial", "supermarket", "kiosk", "mixed_use"},
    "housing": {"apartments", "residential", "dormitory", "house", "detached", "terrace", "semidetached_house"},
    "employment": {"office", "civic", "government", "library", "school", "college", "kindergarten",
                   "university", "hospital", "fire_station"},
    "service": AUXILIARY | {"industrial", "warehouse", "service", "parking", "outbuilding"},
}

KNOWN_USES = frozenset().union(*USES.values())


@dataclass(frozen=True)
class CityProfile:
    title: str
    version: str
    sha256: str
    grid: Grid
    views: dict
    districts: tuple
    defaults: dict
    finishes: dict
    pitches: dict
    sources: tuple
    jev: JevBuildingUse | None = None

    def classify(self, baseline, tags, height, footprint, seed):
        """Use the city's compatible family pool when direct style tags are absent."""
        if tags.get("building:material") or tags.get("start_date"):
            return baseline
        use = tags.get("building:use") or tags.get("building") or ""
        if use in USES["service"]:
            group = "service"
        elif tags.get("shop") or use in USES["retail"]:
            group = "retail"
        elif use in USES["housing"]:
            low_house = use in {"house", "detached", "terrace", "semidetached_house"}
            compact_home = use == "residential" and height < 10 and footprint.area < 230
            group = "low_housing" if low_house or compact_home else "housing"
        elif tags.get("office") or use in USES["employment"]:
            group = "employment"
        elif footprint.area < 230 and height < 10:
            group = "small_untyped"
        else:
            group = "untyped"
        point = footprint.representative_point()
        district, rules = next(((name, rules) for name, area, rules in self.districts if area.covers(point)),
                               ("default", self.defaults))
        source = "city use and footprint prior"
        if self.jev is not None and group in {"untyped", "small_untyped"}:
            decision = self.jev.decide(building_state(tags, district, footprint, KNOWN_USES))
            predicted = decision.get("choice")
            applied = predicted in USES and bool(rules.get(predicted, self.defaults.get(predicted)))
            baseline = {**baseline, "jev": {**decision, "applied": applied}}
            if applied:
                group = predicted
                source = "Jev building-use choice"
        choices = rules.get(group, self.defaults.get(group))
        if not choices:
            return baseline
        return {**baseline, "family": choices[seed % len(choices)], "city_style_group": group,
                "city_district": district, "composition_source": source}

    def wall_finish(self, tags, family, seed):
        choices = self.finishes.get(family)
        if choices and not tags.get("building:material"):
            return choices[seed % len(choices)]
        return authored_wall_role(tags, family, seed)


def load_city_profile(path, *, bounds=None):
    raw = path.read_bytes()
    data = json.loads(raw)
    grid = Grid(data["bounds"] if bounds is None else bounds)
    views = data["views"]
    if not views or "Overview" in views:
        raise ValueError("City profiles need at least one district view and reserve the Overview name")

    def project_rectangle(rectangle):
        west, south, east, north = rectangle
        x0, z0 = grid.project(west, north)
        x1, z1 = grid.project(east, south)
        return box(x0, z0, x1, z1)

    if bounds is not None:
        clipped = {}
        for name, rectangle in views.items():
            local = project_rectangle(rectangle).intersection(grid.polygon)
            if local.area > 0:
                x0, z0, x1, z1 = local.bounds
                west, south = grid.lonlat(x0, z1)
                east, north = grid.lonlat(x1, z0)
                clipped[name] = (west, south, east, north)
        views = clipped or {"Selected area": grid.bounds}

    def validate_rules(rules):
        groups = {*USES, "low_housing", "small_untyped", "untyped"}
        if set(rules) - groups or any(not pool or set(pool) - FAMILIES.keys() for pool in rules.values()):
            raise ValueError("City profile contains an unknown use, facade family, or empty family pool")
        return rules

    districts = []
    for district in data.get("districts", []):
        districts.append((district["name"], project_rectangle(district["bounds"]), validate_rules(district["families"])))
    finishes = data.get("wall_finishes", {})
    valid_materials = PERIOD_M.keys() - ROOF_ROLES - {"display_glass", "display_glass_warm"}
    if set(finishes) - FAMILIES.keys() or any(not pool or set(pool) - valid_materials for pool in finishes.values()):
        raise ValueError("City profile contains an unknown facade family or wall finish")
    pitches = data.get("bay_pitch_scale", {})
    if set(pitches) - FAMILIES.keys() or any(not .75 <= value <= 1.25 for value in pitches.values()):
        raise ValueError("City profile bay pitch must be between 0.75 and 1.25 of the shared family")
    return CityProfile(data["title"], data["version"], sha256(raw).hexdigest(), grid, views,
                       tuple(districts), validate_rules(data["families"]), finishes, pitches,
                       tuple(data.get("sources", ())))
