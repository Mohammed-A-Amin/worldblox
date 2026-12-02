from scripts import discover_building_photos as photos


def test_discovery_preserves_identity_license_and_date_evidence(monkeypatch):
    def api(cache, base, **params):
        if base == photos.DATA:
            return {
                "entities": {
                    "Q1": {
                        "claims": {
                            "P18": [
                                {"mainsnak": {"datavalue": {"value": "Old_Name.jpg"}}}
                            ]
                        },
                        "sitelinks": {"commonswiki": {"title": "Category:Example"}},
                    }
                }
            }
        if params.get("list") == "categorymembers":
            return {
                "query": {
                    "categorymembers": [
                        {"title": "File:Facade.jpg"},
                        {"title": "File:Plan.pdf"},
                    ]
                }
            }
        return {
            "query": {
                "redirects": [{"from": "File:Old Name.jpg", "to": "File:Facade.jpg"}],
                "pages": [
                    {
                        "title": "File:Facade.jpg",
                        "imageinfo": [
                            {
                                "url": "https://example.test/file",
                                "sha1": "0",
                                "width": 1500,
                                "height": 1100,
                                "mime": "image/jpeg",
                                "descriptionurl": "https://example.test/page",
                                "timestamp": "2020-01-01T00:00:00Z",
                                "extmetadata": {
                                    "Artist": {"value": "<i>Example Author</i>"},
                                    "LicenseShortName": {"value": "CC BY 4.0"},
                                    "LicenseUrl": {
                                        "value": "https://creativecommons.org/licenses/by/4.0/"
                                    },
                                },
                            }
                        ],
                    }
                ],
            }
        }

    monkeypatch.setattr(photos, "api", api)
    inv = {
        "w1": {"wikidata": "Q1", "wikimedia_commons": None},
        "w2": {"wikidata": None, "wikimedia_commons": "Category:Example"},
    }
    collections, files = photos.resolve_targets(None, inv)
    status = photos.direct_members(None, collections, files, 150)
    assert status["Category:Example"]["direct_files_listed"] == 2
    assert "File:Plan.pdf" not in files
    catalog, missing = photos.file_metadata(None, files)
    assert not missing
    item = catalog["File:Facade.jpg"]
    assert {"w1", "w2"} == {e["feature_id"] for e in item["building_links"]}
    assert len(item["building_links"]) == 3
    assert item["recognized_license_metadata"] and item["artist"] == "Example Author"
    assert item["file_version_uploaded_at"] and item["capture_date_as_reported"] is None


def test_category_limit_reports_unfetched_files(monkeypatch):
    def page(cache, base, **params):
        assert params["cmlimit"] == 1
        return {
            "query": {"categorymembers": [{"title": "File:Exterior.jpg"}]},
            "continue": {"cmcontinue": "next", "continue": "-||"},
        }

    monkeypatch.setattr(photos, "api", page)
    collections = {"Category:Example": {("w1", "OSM wikimedia_commons")}}
    files = {"File:Exterior.jpg": set()}
    state = photos.direct_members(None, collections, files, limit=1)
    assert state["Category:Example"] == {
        "direct_files_listed": 1,
        "more_direct_files": True,
    }
