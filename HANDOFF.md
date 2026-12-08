# Worldblox teammate handoff

Start here if you’re taking over the Berkeley generator. We paused the research on December 2, 2026, after trial P508. This checkpoint lets you inspect the work immediately and rebuild the last pair when the team resumes. The current scope is exterior generation at walking distance. Gameplay, interiors and a campus-wide agent correction pass are outside this milestone.

## Seoul Gangnam build

Added December 7, 2026. About 500 m around Gangnam Station. After the setup below, install `fiona` (missing from `pyproject.toml`) and build into a new folder:

```sh
python -m pip install fiona
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/seoul \
  --city-profile worldblox/data/cities/seoul-gangnam.json \
  --streetscape --road-details \
  --landmarks worldblox/data/cities/seoul-gangnam-landmarks.json \
  --auto-styles worldblox/data/cities/seoul-auto-styles.json
```

Open the `.rbxlx` in `build/seoul/Roblox Studio/` and press Play. The city appears once loading finishes.

- `--road-details` ([code](worldblox/road_details.py)) adds lane lines, crosswalks, traffic lights, guard rails, street objects and subway entrances.
- `--landmarks` ([code](worldblox/landmarks.py)) gives 9 buildings a hand-picked glass color and window pattern.
- `--auto-styles` styles the rest by height: glass towers from 60 m, offices from 15 m, and shop signs on lower buildings. Edit the JSON to change styles.
- `--photo-walls` ([code](worldblox/photo_walls.py)) puts straightened photos on walls. The final build doesn't use it.

**Real:** building outlines, road lines and mapped crossings, signals and station entrances from OpenStreetMap; heights from map and elevation data, some estimated. **Made up:** automatic building styles, shop signs, guard rails, street objects and some traffic lights. Building shapes are simple extrusions. No photos are used as textures and no computer vision reads them.

The landmark colors were judged by eye from Wikimedia Commons photos: [Samsung headquarters](https://commons.wikimedia.org/wiki/File:Samsung_headquarters.jpg) by Oskar Alexanderson (CC BY-SA 2.0), [Gangnam Station Exit 8](https://commons.wikimedia.org/wiki/File:Gangnam_Station_Exit_8.jpg) by Christian Bolz (CC BY-SA 4.0), and two Gangnam street views by Bohao Zhao (CC BY 3.0).

## What to open

- [Project report and image gallery](WORLDBLOX.md) for the actual results, sources, baselines and failures. The report images in `research/progress-images/` ship in Git.
- [Trial ledger](research/TRIALS.md) for individual decisions. Search P485 for the multi-path fit, P501 for the failed Hearst window placement, and P505–508 for the paving repair.
- [Compiler](worldblox/build.py), [road and scenery geometry](worldblox/mapdata.py), [mesh verifier](worldblox/verify.py) and [tests](tests) for implementation. [Plan](PLAN.md) records the wider research agenda.
- [Repo skill](.agents/skills/worldblox-generator/SKILL.md) for the experiment workflow. In Codex open this checkout and invoke `$worldblox-generator`. An agent without skill discovery can read the file directly.

## The last change

At a Berkeley junction, a footway and service road emitted different materials on the same plane. This produced dark triangular patches in the walking render. The generator now trims inferred footway pavement where it shares an endpoint with a differently surfaced service road. Mapped footway surfaces, marked crossings and grade separations remain protected. At the original four-way test site, multi-material overlap fell from 3,612 probes to zero. All 25,921 covered/uncovered classifications stayed the same. Screening found 30 affected footways. [Measured case and way IDs](research/transfer/path-junctions/service-overlap-grade.json)

The last two full builds used `--regional-evidence` over the default Berkeley bounds. Both had 66 tiles, 400 building features and 115 checked terrain edges. The before mesh had 1,608,116 triangles and the after mesh had 1,608,260. Both passed the topology check. A fresh-checkout replay has since covered all 30 ways. The remaining overlaps and the latest assembly still need visual review. South Hall’s specialist model, the accumulated experimental campus and these paired regional replays are separate builds. [Before receipt](research/checkpoint/service-before-verification.json) · [After receipt](research/checkpoint/service-after-verification.json) · [Original assembly and tile hashes](research/checkpoint/service-replay-digests.json)

## Start from a fresh clone

Use Python 3.12 and run from the repo root. No model API key is needed for the procedural generator or this replay.

```sh
git clone https://github.com/Mohammed-A-Amin/worldblox.git
cd worldblox
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q tests
```

To include the research tests collected outside the core test directory, install the photogrammetry extra and add the two research helper directories to the module path.

```sh
python -m pip install -e '.[test,photogrammetry,ifc]' 'opencv-python-headless==5.1.0.95'
PYTHONPATH=.:research/transfer/return-roofs:research/transfer/entrance-relief python -m pytest -q
```

## Download the original P508 files

Use a fresh checkout with GitHub access. After installing the dependencies above, download the [private P508 release](https://github.com/Mohammed-A-Amin/worldblox/releases/tag/p508-berkeley-replay). Both complete build directories and the two pinned OpenStreetMap responses under `.cache/osm/` are in the ZIP. Your teammate can open [the illustrated Google Doc](https://docs.google.com/document/d/1OBOeqzF2FkZrXcQ1osewROYW2DnWBRxCUoY1Ok4WFyI/edit) or use [the report in this repo](WORLDBLOX.md).

```sh
gh release download p508-berkeley-replay --repo Mohammed-A-Amin/worldblox --pattern worldblox-p508-replay.zip
echo 'b0dbc0687048fc9c67bf4271d032d3f7640c40f3718c105705c6e946699e603d  worldblox-p508-replay.zip' | shasum -a 256 -c -
unzip -n worldblox-p508-replay.zip
python -m worldblox.verify build/service-replay-before
python -m worldblox.verify build/service-replay-after
python research/transfer/path-junctions/grade_service_replay.py build/service-replay-before build/service-replay-after build/service-replay-grade.json
```

The GitHub website also serves the ZIP to signed-in collaborators. This replay needs neither survey downloads nor an API key after package setup. Regenerating the geometry from raw sources is a separate workflow and needs additional survey data.

We ran these checks on an extracted release in a fresh checkout of `fd18f0e` using the existing Python 3.12 environment. Both meshes verified. Across 30 ways and 13,418 sample records, 7,152 originally hit multiple paving materials and 801 did after the change. Zero samples changed between covered and uncovered. The largest measured surface-height change was under 0.000006 m. Samples on different ways can overlap. The next task is to inspect the remaining overlaps in the paired walking views and Studio. [Per-way replay results](research/checkpoint/service-replay-grade.json)

## Optional rebuild from source

Use fresh output directories. On the original workstation both replay directories already exist, so start with the grader command there. To regenerate instead of using the release, start with a separate checkout or fresh output paths. The control disables just the new footway trimming function for the lifetime of one Python process.

```sh
python - <<'PY'
import sys
from unittest.mock import patch
from worldblox.build import main
sys.argv = ["worldblox.build", "--regional-evidence", "--output", "build/service-replay-before"]
with patch("worldblox.mapdata._footway_service_surface", lambda feature, scenery, shape: shape):
    main()
PY
python -m worldblox.build --regional-evidence --output build/service-replay-after
python -m worldblox.verify build/service-replay-before
python -m worldblox.verify build/service-replay-after
python research/transfer/path-junctions/grade_service_replay.py build/service-replay-before build/service-replay-after build/service-replay-grade.json
```

Inspect each grader row for coverage changes, residual multi-material overlap, and maximum height change. Rows can split one way across polygons or tiles. Group by way ID before reporting the number improved. Use the [saved cameras](research/transfer/path-junctions/service-replay-cameras.json) for the first site and two additional sites. The Blender script reads cameras from the after directory and writes matched PNGs there.

```sh
cp research/transfer/path-junctions/service-replay-cameras.json build/service-replay-after/cameras.json
blender -b -P research/berkeley/walking-detail/render.py -- build/service-replay-before build/service-replay-after
```

Inspect the after GLB in Studio with meter units and anchored meshes. The 28 m ruler should import at 100 studs. Use the [Studio readback](scripts/studio_check.luau) and record what you actually see. Append the results, including regressions, to the ledger before making another geometry change.

For the worldwide generation path, omit `--regional-evidence`. For agent research, use the [separate search instructions](README.md#run-the-agents). The Arnis comparison used richer inputs for Worldblox and measured roof heights on common hits. It cannot isolate the benefit of agents or establish whole-campus street-level accuracy.
