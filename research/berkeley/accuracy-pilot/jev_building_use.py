"""Optional, bounded TypeSafe building-use decisions for the San Francisco compiler."""

import argparse
from hashlib import sha256
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import shapely
from shapely.affinity import translate


MODEL = "jev-1.14.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
QUESTION_PATH = Path(__file__).with_name("jev-placement.json")
OPTIONS = {"housing", "retail", "employment", "service", "abstain"}


def building_state(tags, district, footprint, known_uses):
    """Expose only the map fields and centered geometry used in the blinded pilot."""
    clean = {}
    for key in ("building", "building:use"):
        if value := tags.get(key):
            clean[key] = value if value in known_uses or value == "yes" else "other"
    for key in ("shop", "office", "building:material", "start_date"):
        if tags.get(key):
            clean[key] = "present"
    height, source = 8.0, "fixed_default"
    for key, scale in (("height", 1), ("building:height", 1), ("building:levels", 3)):
        raw = str(tags.get(key, ""))
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:m)?\s*", raw)
        if match and math.isfinite(value := float(match.group(1)) * scale) and value > 0:
            height, source = value, key
            break
    centered = translate(footprint, -footprint.centroid.x, -footprint.centroid.y)
    geometry = shapely.set_precision(centered, 0.01)
    return dict(tags=clean, district=district, height_m=height, height_source=source,
                footprint_area_m2=round(footprint.area, 2),
                footprint_m=json.loads(shapely.to_geojson(geometry)))


def read_choice(response):
    if not isinstance(response, dict) or response.get("model") != MODEL:
        raise ValueError("Unexpected Jev model")
    answer = response["answers"]["building_use"]
    if not isinstance(answer, dict) or not isinstance(answer.get("probabilities"), dict):
        raise ValueError("Invalid Jev choice structure")
    choice, probabilities = answer["choice"], answer["probabilities"]
    if answer["type"] != "choice" or choice not in OPTIONS or set(probabilities) != OPTIONS:
        raise ValueError("Incomplete Jev building-use response")
    values = [answer["confidence"], *probabilities.values()]
    if not all(type(v) in (int, float) and 0 <= v <= 1 for v in values):
        raise ValueError("Invalid Jev probability or confidence")
    if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-5):
        raise ValueError("Invalid Jev probability distribution")
    if probabilities[choice] < max(probabilities.values()):
        raise ValueError("Selected Jev choice is below another option's probability")
    return dict(model=MODEL, choice=choice, probabilities=probabilities, confidence=answer["confidence"])


class JevBuildingUse:
    def __init__(self, directory, max_calls):
        if max_calls < 0:
            raise ValueError("Jev call limit must be nonnegative")
        self.directory = Path(directory)
        self.remaining = max_calls
        self.questions = json.loads(QUESTION_PATH.read_text())

    def request_body(self, state):
        payload = dict(model=MODEL, state=state, questions=self.questions)
        return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()

    def fingerprint(self, state):
        # The map index stores one-part multipolygons. Studio may read the same ring as a polygon,
        # starting at a different corner. They are the same evidence for a recorded decision.
        geom = shapely.from_geojson(json.dumps(state["footprint_m"]))
        if geom.geom_type == "MultiPolygon" and len(geom.geoms) == 1:
            geom = geom.geoms[0]
        geom = shapely.normalize(shapely.transform(geom, lambda coordinates: coordinates + 0.0))
        canonical_state = {**state, "footprint_m": shapely.to_wkb(geom, hex=True, byte_order=1)}
        canonical = dict(model=MODEL, state=canonical_state, questions=self.questions)
        data = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(data.encode()).hexdigest()

    def store(self, fingerprint, response):
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=self.directory, delete=False) as tmp:
            json.dump(response, tmp, allow_nan=False)
        os.replace(tmp.name, self.directory / (fingerprint + ".json"))

    def decide(self, state):
        body = self.request_body(state)
        fingerprint = self.fingerprint(state)
        path = self.directory / (fingerprint + ".json")
        if path.exists():
            try:
                answer = read_choice(json.loads(path.read_bytes()))
                return dict(status="cached", request_sha256=fingerprint, **answer)
            except (ValueError, KeyError, TypeError):
                # A partial or older incompatible file cannot drive a mesh selection.
                pass
        if not self.remaining:
            return dict(status="call_limit", request_sha256=fingerprint)
        key = os.environ.get("TYPESAFE_API_KEY")
        if not key:
            return dict(status="missing_key", request_sha256=fingerprint)
        self.remaining -= 1
        req = Request(ENDPOINT, data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {key}",
        })
        try:
            with urlopen(req, timeout=10) as result:
                response = json.load(result)
            answer = read_choice(response)
        except HTTPError as exc:
            return dict(status=f"http_{exc.code}", request_sha256=fingerprint)
        except (URLError, OSError, HTTPException):
            return dict(status="connection_failed", request_sha256=fingerprint)
        except (ValueError, KeyError, TypeError):
            return dict(status="invalid_response", request_sha256=fingerprint)
        self.store(fingerprint, response)
        return dict(status="received", request_sha256=fingerprint, **answer)


def import_responses(inputs, responses, question, directory):
    """Replay a completed Playground run made with this exact question and map state."""
    chooser = JevBuildingUse(directory, 0)
    if json.loads(question.read_text()) != chooser.questions:
        raise ValueError("The recorded question must match the compiler placement question")
    states = {}
    for line in inputs.read_text().splitlines():
        state = json.loads(line)
        ident = state.pop("case_id")
        if ident in states:
            raise ValueError("Duplicate input case ID")
        states[ident] = state
    verified = {}
    for line in responses.read_text().splitlines():
        row = json.loads(line)
        ident = row["case_id"]
        if ident not in states or ident in verified:
            raise ValueError("Unknown or duplicate response case ID")
        read_choice(row["response"])
        verified[ident] = row["response"]
    if not states or states.keys() != verified.keys():
        raise ValueError("Every input needs one recorded response")
    for ident, state in states.items():
        fingerprint = chooser.fingerprint(state)
        chooser.store(fingerprint, verified[ident])
    return len(verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import a completed building-use run for offline compiler replay.")
    parser.add_argument("inputs", type=Path, help="Blinded JSONL with a case_id per map state")
    parser.add_argument("responses", type=Path, help="Returned JSONL with case_id and the original response object")
    parser.add_argument("question", type=Path, help="The question JSON that was actually submitted")
    parser.add_argument("directory", type=Path, help="The build cache's jev-building-use directory")
    args = parser.parse_args()
    print(f"Imported {import_responses(args.inputs, args.responses, args.question, args.directory)} Jev responses.")
