import importlib
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import numpy as np
import pytest
from shapely import box


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def city_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "research/berkeley/accuracy-pilot"))
    profile_module = importlib.import_module("city_profile")
    profile = profile_module.load_city_profile(ROOT / "worldblox/data/cities/san-francisco.json")
    return profile, importlib.import_module("jev_building_use"), importlib.import_module("facades")


def response(choice):
    classes = ("housing", "retail", "employment", "service", "abstain")
    return {"model": "jev-1.14.0", "answers": {"building_use": {
        "type": "choice", "choice": choice, "confidence": 0.43,
        "probabilities": {key: 0.8 if key == choice else 0.05 for key in classes},
    }}}


def test_planner_uses_compatible_mesh_family_and_can_replay(city_modules, tmp_path, monkeypatch):
    city, jev, facades = city_modules
    feature = ("w-test", box(1000, 1000, 1010, 1020),
               {"building": "yes", "building:levels": "2", "name": "private name", "addr:street": "private street"})
    survey = SimpleNamespace(provenance={}, ground=lambda x,y: np.zeros_like(x),
                             surface=lambda x,y: np.full_like(x, np.nan))
    def plan(profile):
        catalog = {"identities": {}, "by_family": facades.FAMILIES, "city": profile}
        return facades.plan_building_families([feature], SimpleNamespace(features=[]), survey, catalog)["w-test"]

    def post(req, timeout):
        assert req.full_url == "https://api.typesafe.ai/v1/systemone" and timeout > 0
        body = json.loads(req.data)
        assert body["model"] == jev.MODEL
        assert body["questions"] == json.loads(jev.QUESTION_PATH.read_text())
        state = body["state"]
        assert state["tags"] == {"building": "yes"}
        assert (state["height_m"], state["height_source"]) == (6.0, "building:levels")
        assert state["footprint_area_m2"] == 200 and state["district"] == "default"
        assert set(map(tuple,state["footprint_m"]["coordinates"][0])) == {(-5,-10),(5,-10),(5,10),(-5,10)}
        assert "private" not in req.data.decode()
        return io.BytesIO(json.dumps(response("retail")).encode())

    monkeypatch.setattr(jev, "urlopen", post)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-only")
    assert plan(city)["family"] != "street_retail"
    result = plan(replace(city, jev=jev.JevBuildingUse(tmp_path, 1)))
    assert (result["family"], result["city_style_group"], result["composition_source"]) == (
        "street_retail", "retail", "Jev building-use choice")
    assert result["jev"]["applied"] and result["jev"]["confidence"] == 0.43
    assert result["jev"]["probabilities"]["retail"] == 0.8
    monkeypatch.delenv("TYPESAFE_API_KEY")
    monkeypatch.setattr(jev, "urlopen", lambda *args, **kwargs: pytest.fail("Replay contacted TypeSafe"))
    replay = plan(replace(city, jev=jev.JevBuildingUse(tmp_path, 0)))
    assert replay["family"] == result["family"] and replay["jev"]["status"] == "cached"


@pytest.mark.parametrize("scenario", ["abstain", "unsupported", "network", "missing_key", "limit", "bad_reply"])
def test_fallback_preserves_original_selection(city_modules, tmp_path, monkeypatch, scenario):
    city, jev, _ = city_modules
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-only")
    if scenario == "missing_key":
        monkeypatch.delenv("TYPESAFE_API_KEY")

    def post(*args, **kwargs):
        if scenario == "network":
            raise URLError("unavailable")
        if scenario in {"missing_key", "limit"}:
            pytest.fail("No request was authorized by the call limit or credential")
        data = response("employment" if scenario == "unsupported" else "abstain")
        if scenario == "bad_reply":
            data["answers"]["building_use"]["confidence"] = 2
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(jev, "urlopen", post)
    args = ({"family": "restrained"}, {"building": "yes"}, 8.0, box(1000,1000,1010,1020), 4)
    expected = city.classify(*args)
    chooser = jev.JevBuildingUse(tmp_path, 0 if scenario == "limit" else 1)
    result = replace(city, jev=chooser).classify(*args)
    decision = result.pop("jev")
    assert result == expected and not decision["applied"]
    assert decision["status"] == {"network": "connection_failed", "limit": "call_limit",
                                  "bad_reply": "invalid_response", "missing_key": "missing_key"}.get(scenario, "received")


def test_direct_map_evidence_bypasses_jev(city_modules, tmp_path, monkeypatch):
    city, jev, _ = city_modules
    chooser = jev.JevBuildingUse(tmp_path, 2)
    monkeypatch.setattr(chooser, "decide", lambda *args: pytest.fail("Mapped evidence already available"))
    for tags in ({"building": "apartments"}, {"building": "yes", "building:material": "brick"}):
        args = ({"family": "restrained"}, tags, 8, box(0,0,10,20), 4)
        assert replace(city, jev=chooser).classify(*args) == city.classify(*args)


def test_import_matches_cases_and_requires_a_complete_frozen_run(city_modules, tmp_path):
    _, jev, _ = city_modules
    inputs, recorded = tmp_path/"inputs.jsonl", tmp_path/"responses.jsonl"
    states = [jev.building_state({"building": "yes"}, d, box(0,0,10,20), set())
              for d in ("North Beach", "Dogpatch")]
    rows = [{"case_id": str(i), **s} for i, s in enumerate(states)]
    inputs.write_text("".join(json.dumps(r)+"\n" for r in rows))
    replies = [{"case_id": "1", "response": response("service")}, {"case_id": "0", "response": response("housing")}]
    recorded.write_text(json.dumps(replies[0])+"\n")
    cache = tmp_path/"cache"
    with pytest.raises(ValueError, match="Every input"):
        jev.import_responses(inputs, recorded, jev.QUESTION_PATH, cache)
    assert not cache.exists()
    recorded.write_text("".join(json.dumps(r)+"\n" for r in replies))
    assert jev.import_responses(inputs, recorded, jev.QUESTION_PATH, cache) == 2
    chooser = jev.JevBuildingUse(cache, 0)
    assert [chooser.decide(s)["choice"] for s in states] == ["housing", "service"]
    wrong = tmp_path/"other-question.json"
    wrong.write_text("{}")
    with pytest.raises(ValueError, match="recorded question"):
        jev.import_responses(inputs, recorded, wrong, cache)


def test_cache_key_accepts_equivalent_geojson_and_retains_real_state_changes(city_modules, tmp_path):
    _, jev, _ = city_modules
    chooser = jev.JevBuildingUse(tmp_path, 0)
    row = jev.building_state({"building":"yes"}, "default", box(0,0,10,20), set())
    key = chooser.fingerprint(row)
    ring = row["footprint_m"]["coordinates"][0][:-1]
    ring = list(reversed(ring))
    ring = ring[2:] + ring[:2]
    reshaped = dict(reversed(row.items()))
    reshaped["footprint_m"] = {"type":"MultiPolygon","coordinates":[[[*ring, ring[0]]]]}
    assert chooser.fingerprint(reshaped) == key
    assert chooser.fingerprint({**row,"district":"Dogpatch"}) != key
    chooser.questions = {"building_use": dict(reversed(chooser.questions["building_use"].items()))}
    assert chooser.fingerprint(row) == key


def test_selected_choice_must_have_maximum_probability(city_modules):
    _, jev, _ = city_modules
    data = response("housing")
    answer = data["answers"]["building_use"]
    answer["choice"] = "retail"
    with pytest.raises(ValueError, match="below"):
        jev.read_choice(data)
    answer["probabilities"].update(housing=0.425,retail=0.425)
    assert jev.read_choice(data)["choice"] == "retail"
