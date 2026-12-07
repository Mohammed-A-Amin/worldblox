# Berkeley accuracy pilot

The pilot builds Sproul Plaza, Hearst/Giannini, and Telegraph/Bancroft as three local Studio places. The candidate uses native placement of shared textured MeshParts, LiDAR-based ground and roof geometry, mapped entrances, and East Bay paving. Its walls record measured door anchors and inferred facade modules separately. South Hall supplies no facade images, special geometry, or scoring evidence.

## Replay

Run from the repository root in the Worldblox Python 3.12 environment. The regional generator uses the existing USGS, NAIP and OSM adapters. Keep the frozen map files and the East Bay impervious ZIP at `.cache/east-bay-landcover/impervious.zip`. The optional City/Pictometry roof-outline check reads `.cache/berkeley-pilot/city-roofs.geojson`. That layer provides a diagnostic comparison and does not change the delivered walls.

```sh
.venv/bin/python research/berkeley/accuracy-pilot/freeze.py build/berkeley-accuracy/evaluation-freeze.json
uv run --no-project --python 3.12 --with torch --with 'transformers>=4.52,<5' --with pillow \
  research/berkeley/accuracy-pilot/references.py build/berkeley-accuracy/reference-scores.json
.venv/bin/python research/berkeley/accuracy-pilot/prefetch_naip.py
.venv/bin/python research/berkeley/accuracy-pilot/build_pilot.py build/berkeley-accuracy
for site in 'Sproul Plaza' 'Hearst and Giannini' 'Telegraph and Bancroft'; do
  .venv/bin/python research/berkeley/accuracy-pilot/capture_pilot.py "build/berkeley-accuracy/$site"
done
.venv/bin/python research/berkeley/accuracy-pilot/report.py build/berkeley-accuracy
```

Keep the generated place and the companion files together when you use **Open in Roblox Studio.command**. Open the place and press **Play** to walk the scene. The asset buffers are embedded and Studio builds them per session. The matched captures use one Studio viewport per site. The scene coordinates and field of view are shared between variants. Some cameras are below the baseline surface because of the baseline height error. Use `capture_pilot.py ... --street-height` for the supplementary comparison at the same height above each version of the local ground.

The labelled Giannini opening regression uses the independently registered camera projection from the existing study. Fetch the three COLMAP binary files at the revision and paths in `../giannini-views/fetch.py`. Run `giannini_check.py` with pycolmap 4.2.1, NumPy, SciPy, Shapely, trimesh and pyproj. It checks the pinned checksums and projects the attached meshes, with a result independent of the frozen 24-building split. KartaView frame candidates in the split are tracked separately with their sequence IDs and missing registration status.

## Campus family and reference budget pilot

Keep the existing three-area facade-fix build as the comparison baseline. The campus run freezes the 66-tile inventory and photographic holdouts, then prepares its roof geometry from the regional NAIP and USGS caches. Use the host's trusted certificate store when adding uncached NAIP imagery. The photo manifest preserves credits and distinguishes candidates from reviewed crops. Unregistered views support style review.

```sh
out=build/berkeley-campus-roof-recheck
baseline=build/berkeley-facade-fix
runner=research/berkeley/accuracy-pilot
mkdir -p "$out"
cp "$baseline/evaluation-freeze.json" "$out/"
export PYTHONPATH=.
.venv/bin/python "$runner/campus_freeze.py" "$out/campus-freeze.json" --previous "$out/evaluation-freeze.json"
.venv/bin/python "$runner/campus_references.py" "$out"
PYTHONPATH=.:.venv/lib/python3.12/site-packages uv run --no-project --python 3.12 \
  --with torch --with 'transformers>=4.52,<5' --with pillow \
  python "$runner/review_campus.py" "$out"
.venv/bin/python "$runner/roof_guides.py" "$out" --baseline "$baseline" --binary /path/to/roofer/bin/roofer
.venv/bin/python "$runner/assemble_campus_pilot.py" "$out" --baseline "$baseline"
for site in 'Sproul Plaza' 'Hearst and Giannini' 'Telegraph and Bancroft'; do
  .venv/bin/python "$runner/capture_pilot.py" "$out/$site" --campus-pilot
done
.venv/bin/python "$runner/campus_report.py" "$out"
```

The reference-budget trial excludes the target building and its photo sequence before sampling reference buildings. It chooses the smallest cap on the development split, then checks it on the frozen holdouts. The places use map-only classification when the photo arm lacks enough held-out support.
