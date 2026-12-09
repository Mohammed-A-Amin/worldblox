import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from worldblox.global_survey import _available, _fetch_grid
from worldblox.grid import Grid
from worldblox.survey import prepare_survey


class GlobalSurveyTests(unittest.TestCase):
    grid = Grid((1.771, 48.2182, 1.773, 48.2198))

    def test_bathymetry_requires_corroborated_ocean_before_flattening(self):
        def scene(layer, lon, lat, wanted, records, absent=None):
            values = np.full(lon.shape, np.nan, dtype=np.float32)
            if absent is not None:
                absent[:] = True
                # An existent DEM tile with missing cells does not corroborate ocean.
                absent[0, 0] = False
            if layer == "relief":
                values[:] = -20
            if layer == "cover":
                values[0, 1] = 30
            return values

        with patch("worldblox.global_survey._sample_layer", side_effect=scene):
            ground, cover, info = _fetch_grid(self.grid)
        self.assertEqual(ground[0, :3].tolist(), [-20, -20, 0])
        self.assertEqual(cover[0, :3].tolist(), [0, 30, 80])
        self.assertEqual(info["ocean_bathymetry_supported_posts"], ground.size - 2)

    def test_automatic_coarse_survey_has_no_roof_measurements_and_reuses_snapshot(self):
        def scene(layer, lon, lat, wanted, records, absent=None):
            result = np.full(lon.shape, np.nan, dtype=np.float32)
            if layer == "dem90":
                result[wanted] = 45.0
            elif layer == "cover":
                result[wanted] = 40.0
            return result

        with tempfile.TemporaryDirectory() as directory:
            with patch("worldblox.global_survey._sample_layer", side_effect=scene):
                survey = prepare_survey(self.grid, directory)
            self.assertEqual(survey.ground(15, [0, 21]).tolist(), [45.0, 45.0])
            self.assertEqual(survey.landcover(0, 0).item(), 40)
            self.assertTrue(np.isnan(survey.surface(0, 0)))
            self.assertTrue(np.isnan(survey.reference_surface(0, 0)))
            self.assertIsNone(survey.nir(0, 0))
            with patch(
                "worldblox.global_survey._fetch_grid",
                side_effect=AssertionError("unexpected request"),
            ):
                self.assertEqual(
                    prepare_survey(self.grid, directory).provenance, survey.provenance
                )
                next(Path(directory).rglob("terrain.npz")).write_bytes(b"bad snapshot")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    prepare_survey(self.grid, directory)

    def test_frozen_tiffs_keep_public_provenance_and_skip_network(self):
        with tempfile.TemporaryDirectory() as cache:
            tile = Path(cache) / "frozen.tif"
            with rasterio.open(
                tile, "w", driver="GTiff", width=4, height=4, count=1,
                dtype="uint8", crs="EPSG:4326", transform=from_origin(1.6, 48.4, .1, .1),
            ) as out:
                out.write(np.full((4, 4), 30, dtype=np.uint8), 1)

            with patch("worldblox.global_survey._available", side_effect=AssertionError("network")):
                ground, cover, info = _fetch_grid(
                    self.grid, resolve_tile=lambda url: (True, "frozen version", str(tile))
                )
        np.testing.assert_array_equal(ground, 30)
        np.testing.assert_array_equal(cover, 30)
        self.assertEqual([s["layer"] for s in info["sources"]], ["dem30", "cover"])
        self.assertTrue(all(s["url"].startswith("https://") for s in info["sources"]))
        self.assertTrue(all(s["source_version"] == "frozen version" for s in info["sources"]))

    def test_permission_failure_is_not_absent_coverage(self):
        url = "https://example.test/tile.tif"
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(url, 403, "denied", {}, None),
        ):
            with self.assertRaises(urllib.error.HTTPError):
                _available(url)
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(url, 404, "absent", {}, None),
        ):
            self.assertEqual(_available(url), (False, None))
