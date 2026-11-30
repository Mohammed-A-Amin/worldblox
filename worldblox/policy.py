"""Small inspectable policy language; candidates can branch only on input observations."""

from dataclasses import asdict, dataclass

import numpy as np

from .buildings import RoofPolicy

FIELDS = ("neighbors", "distance_power", "plane_blend", "canopy_threshold", "outlier_m")
FEATURES = ("sample_count", "height_spread", "canopy_fraction")
LIMITS = {
    "neighbors": (2, 24),
    "distance_power": (0.3, 4),
    "plane_blend": (0, 1),
    "canopy_threshold": (0.1, 1),
    "outlier_m": (0.5, 15),
}


@dataclass(frozen=True)
class Rule:
    feature: str
    above: float
    use: dict


@dataclass(frozen=True)
class PolicyProgram:
    name: str
    base: dict
    rules: tuple

    def resolve(self, building, mask):
        source = building.samples
        elevations = source.surface if mask is None else source.surface[mask]
        canopy = source.ndvi if mask is None else source.ndvi[mask]
        signals = {
            "sample_count": len(elevations),
            "height_spread": 0.0,
            "canopy_fraction": 0.0,
        }
        if len(elevations):
            signals["height_spread"] = float(
                np.quantile(elevations, 0.9) - np.quantile(elevations, 0.1)
            )
            signals["canopy_fraction"] = float(np.mean(canopy > 0.35))
        args = dict(self.base)
        for rule in self.rules:
            if signals[rule.feature] > rule.above:
                args.update(rule.use)
                break
        return RoofPolicy(name=self.name, **args)


def _values(raw, partial):
    if (
        not isinstance(raw, dict)
        or not set(raw) <= set(FIELDS)
        or (not partial and set(raw) != set(FIELDS))
    ):
        raise ValueError("Unknown or missing roof parameters")
    result = {}
    for key, val in raw.items():
        if (
            isinstance(val, bool)
            or not isinstance(val, (float, int))
            or not np.isfinite(val)
        ):
            raise ValueError("Non-numeric policy parameter")
        lo, hi = LIMITS[key]
        if not lo <= val <= hi or (key == "neighbors" and int(val) != val):
            raise ValueError(f"Outside policy bounds: {key}")
        result[key] = int(val) if key == "neighbors" else float(val)
    return result


def read_program(raw, name=None):
    if "base" not in raw:
        return RoofPolicy(**raw)
    base = _values(raw["base"], False)
    rules = []
    if len(raw["rules"]) > 2:
        raise ValueError("At most two conditional overrides")
    for rule in raw["rules"]:
        if rule["feature"] not in FEATURES or not np.isfinite(float(rule["above"])):
            raise ValueError("Invalid conditional feature or threshold")
        rules.append(
            Rule(rule["feature"], float(rule["above"]), _values(rule["use"], True))
        )
    return PolicyProgram(name or raw["name"], base, tuple(rules))


def program_of(policy):
    if isinstance(policy, PolicyProgram):
        return asdict(policy)
    data = asdict(policy)
    return {"name": data.pop("name"), "base": data, "rules": []}
