"""Deterministic geometry families and source-gated visual classification."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import product
import hashlib
import json
import math


@dataclass(frozen=True)
class Family:
    window: str
    side: str
    pitch_m: float
    floor_m: float
    trim: str
    material: str
    prompt: str


FAMILIES = {
    "classical_masonry": Family("MasonrySash", "Sash", 3.25, 3.65, "Cornice", "stone",
                                "classical stone facade with deeply framed punched windows and strong horizontal cornice"),
    "concrete_fins": Family("ConcreteFin", "Ribbon", 3.25, 3.45, "SillBand", "concrete",
                             "modernist concrete facade with thick vertical sunbreakers and recessed glazing"),
    "modern_grid": Family("GridWindow", "Ribbon", 3.2, 3.4, "SillBand", "concrete",
                           "contemporary academic facade with repeated rectilinear metal windows and broad panels"),
    "brick_residential": Family("MasonrySash", "Sash", 3.0, 3.15, "SillBand", "brick",
                                "low rise Berkeley brick residential facade with tall punched sash windows"),
    "residential_bays": Family("BayWindow", "Sash", 3.5, 3.1, "SillBand", "stucco",
                                "Berkeley multiunit residential facade with projecting bay windows and stacked balcony groupings"),
    "wood_residential": Family("Sash", "Sash", 3.2, 3.05, "SillBand", "wood",
                                "small Berkeley wood-sided building with paired windows and restrained trim"),
    "street_retail": Family("Sash", "Sash", 3.1, 3.15, "SillBand", "masonry",
                            "Berkeley storefront with broad ground-level shop glazing, transom and recessed door"),
    "arched_masonry": Family("Fanlight", "MasonrySash", 3.45, 3.7, "Cornice", "stone",
                              "masonry facade with repeated arched windows and horizontal stone courses"),
    "service": Family("Ribbon", "Ribbon", 4.5, 3.5, "", "concrete",
                       "plain service wall with a few horizontal windows and utilitarian openings"),
    "restrained": Family("Sash", "Sash", 3.5, 3.3, "", "unverified",
                          "simple building front with regularly spaced rectangular punched windows"),
}

GEOMETRY = (
    (.73, .83, .93, 1.03, 1.13),
    (.76, .85, .94, 1.03, 1.12),
    (.86, .96, 1.06, 1.16),
    ("even", "paired", "centered"),
    (.66, .83, 1.0, 1.17),
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def eligible_families(review):
    evidence = defaultdict(set)
    for row in review:
        if (row["split"] == "development" and row["review"] == "verified"
                and row["family"] in FAMILIES and row["family"] != "restrained"):
            evidence[row["family"]].add(row["building"])
    return {k: sorted(v) for k, v in sorted(evidence.items()) if len(v) >= 3}


def geometry_signature(name,values):
    width,height,pitch,rhythm,depth=values
    bays=tuple(max(1,min(28,round(span/(FAMILIES[name].pitch_m*pitch))))
               for span in (12.,19.,26.))
    return name,width,height,rhythm,depth,bays


def catalog(review, count=1000):
    supported = eligible_families(review)
    if not supported:
        return dict(families={}, layouts=[], requested=count, status="no_supported_families")
    layouts = procedural_catalog(supported, count)
    return dict(families={key: {**asdict(FAMILIES[key]), "evidence": evidence}
                          for key, evidence in supported.items()}, layouts=layouts,
                requested=count, status="generated")


def procedural_catalog(families, count=1000):
    """Enumerate distinct layouts using shared authored rules and geometry alone."""
    families = sorted(families)
    options = list(product(*GEOMETRY))
    pools = {}
    for name in families:
        ordered=sorted(options,key=lambda values: digest([name,values]))
        chosen, duplicates, seen=[], [], set()
        need=(count+len(families)-1)//len(families)
        for values in ordered:
            signature=geometry_signature(name,values)
            if signature in seen:
                if len(chosen)<need:
                    duplicates.append(len(chosen))
                    chosen.append(None)
                continue
            seen.add(signature)
            if len(chosen)<need:
                chosen.append(values)
            elif duplicates:
                chosen[duplicates.pop(0)]=values
            else:
                break
        if len(chosen)<need or duplicates:
            raise ValueError(f"Not enough distinct geometric layouts for {name}")
        pools[name]=iter(chosen)
    layouts = []
    for index in range(count):
        name = families[index % len(families)]
        width, height, pitch, rhythm, depth = next(pools[name])
        layout = dict(family=name, width=width, height=height, pitch=pitch, rhythm=rhythm, depth=depth)
        layouts.append(dict(id=digest(layout)[:16], **layout))
    return layouts


def map_scores(tags, height, width, depth, frontage):
    use = tags.get("building", "")
    shop = bool(tags.get("shop")) or use in {"retail", "commercial", "mixed_use"}
    housing = use in {"apartments", "dormitory", "residential", "hotel", "house", "detached", "terrace"}
    academic = use in {"university", "school", "college", "civic", "museum"}
    roof = tags.get("roof:shape", "")
    material = tags.get("building:material", "")
    try:
        year = int(tags.get("start_date", "")[:4])
    except ValueError:
        year = 0
    short_wall = min(width, depth)
    road_front = frontage <= 16
    return {
        "classical_masonry": .23 + .25*academic + .65*(1850 <= year <= 1940) + .28*(material == "stone"),
        "arched_masonry": .14 + .3*(use in {"church", "religious"}) + .28*(material == "stone"),
        "concrete_fins": .23 + .25*academic + .65*(1945 <= year <= 1980) + .4*(material == "concrete"),
        "modern_grid": .25 + .25*academic + .65*(year >= 1981) + .2*(height > 16) + .22*(material == "glass"),
        "street_retail": .16 + .85*shop + .18*(road_front and short_wall < 16),
        "residential_bays": .15 + .58*housing + .15*(7 <= height < 18),
        "brick_residential": .15 + .45*housing + .62*(material == "brick"),
        "wood_residential": .12 + .4*(housing and height < 8) + .7*(material == "wood") + .18*(roof in {"gabled", "hipped"}),
        "service": .12 + .94*(use in {"garages", "garage", "parking", "industrial", "warehouse", "service", "roof"}),
        "restrained": .59,
    }


def classify(tags, height, width, depth, frontage, available, image_logits=None):
    scores = map_scores(tags, height, width, depth, frontage)
    options = sorted(set(available) | {"restrained"})
    if image_logits:
        present = {k: image_logits[k] for k in options if k in image_logits}
        peak = max(present.values(), default=0)
        image_scores = {key: math.exp(max(-50, value-peak)) for key, value in present.items()}
        total = sum(image_scores.values())
        for key, probability in image_scores.items():
            scores[key] += .8*probability/total
    ordered = sorted(options, key=lambda name: (-scores[name], name))
    best = ordered[0]
    gap = scores[best] - scores[ordered[1]] if len(ordered) > 1 else 0
    if gap < .1:
        best = "restrained"
    return dict(family=best, confidence_margin=round(gap, 3), abstained=best == "restrained",
                evidence=["mapped_use", "metric_mass", "street_context"] +
                (["verified_wall_crop"] if image_logits else []))


def compose_family(result, tags, height, footprint, seed, *, campus):
    """Resolve weak map classifications into a compatible, stable building composition."""
    use = tags.get("building", "")
    if (tags.get("start_date") or tags.get("building:material") or
            result["family"] in {"street_retail","service"}):
        return result
    area = footprint.area
    academic = use in {"university","school","college","civic","library","museum"}
    housing = use in {"residential","apartments","dormitory","house","detached","terrace"}
    pitched = tags.get("roof:shape") in {"gabled","hipped","half-hipped","mansard"}
    if height <= 9.5 and (pitched or (housing and area < 230)):
        options = ("wood_residential","brick_residential","wood_residential")
    elif housing:
        options = ("brick_residential","residential_bays","residential_bays","modern_grid")
    elif academic or (campus and area >= 200):
        if (height <= 20 and (pitched or footprint.interiors or area >= 520)):
            options = ("classical_masonry","classical_masonry","arched_masonry","concrete_fins")
        elif height >= 19:
            options = ("concrete_fins","modern_grid","concrete_fins","brick_residential")
        else:
            options = ("brick_residential","classical_masonry","concrete_fins","modern_grid")
    elif area < 230 and height <= 11:
        options = ("wood_residential","brick_residential","restrained")
    else:
        options = ("brick_residential","modern_grid","restrained","concrete_fins")
    return {**result,"family":options[seed%len(options)],"composition_source":"footprint and precinct prior"}


def variant(catalog_data, family, seed):
    choices = catalog_data["by_family"].get(family, [])
    if not choices:
        return dict(id="restrained", width=.86, height=.91, pitch=1., rhythm="even", depth=.83)
    return choices[seed % len(choices)]


def station_fraction(index, count, rhythm):
    if rhythm == "paired":
        # Keep each module in its own bay so wall end piers remain consistent.
        return (.61 if index % 2 == 0 else .39) if count >= 2 else .5
    if rhythm == "centered" and count > 2:
        return .57 if index < count//2 else .43 if index >= (count+1)//2 else .5
    return .5
