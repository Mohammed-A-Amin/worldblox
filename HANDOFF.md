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

## Latest campus and baseline

- **Native Berkeley streetscape** builds a full-campus Studio place with LiDAR-backed roofs, mapped ground materials, and procedural facade meshes. Open the generated `.rbxlx` and press **Play**. [Native build and replay](research/transfer/studio-benchmark/native-parity/README.md#replay)

- **P516** combines detailed South Hall, the Stern and Haviland Hall path repairs, the Bauer Wurster and Donner Lab pavement fixes, the Campanile replacement, Wheeler Hall's south facade, and higher-detail ground textures. The complete tile package passed the 66-tile and 115-terrain-edge checks. The combined GLB preserves all 58 South Hall meshes. It has zero glTF errors and the same 14 shading warnings as P509. Studio's standard import remains open. [P516 evidence and checksums](research/berkeley/p516-review.json) · [Local combined GLB](build/berkeley-p516-campus-review/campus-with-south-hall.glb)

- **P510** resolves the main remaining overlap at `w31146009`. It applies the P509 junction rule to footways tagged with the generic `surface=paved` where the adjoining service pavement is eligible. This leaves the existing guards for named materials, marked crossings and grade separations in place. Across six affected footways and 5,024 samples, near-coplanar overlaps fell from 3,105 to 161 with no coverage changes or new overlaps. The main saved view went from 9,333 marked pixels to 79. The combined campus includes the same detailed South Hall. The standard import of that new combined file remains open. [P510 combined GLB](build/berkeley-p510-south-hall/campus-with-south-hall.glb) · [Grade](build/berkeley-p510-paved-joins/grade-vs-p509.json) · [Before-and-after view](build/berkeley-p510-paved-joins/pavement-camera-before-after.png)
- **P509** extends the P508 rule to inferred footways that end at a mapped point partway along an eligible service road. The rule preserves explicit surface tags, marked crossings and grade separations. The regional export passed verification across all 66 tiles and 115 terrain edges with zero detected topology defects. The generator integration passed 169 tests. All 72 affected footways improved in the replay, with near-coplanar overlap down from 35,223 to 560 at 62,172 probes, identical pavement coverage, and a maximum top-height change below 0.007 mm. The matched University House Way diagnostic went from 24,195 marked pixels to 27. [Local campus GLB](build/berkeley-p509/campus.glb) · [Verification](build/berkeley-p509/verification.json) · [Pavement grade](build/berkeley-p509/grade-vs-p508.json) · [Before-and-after view](build/berkeley-p509/camera-comparison/w1377087127.png)
- **P508** is the frozen baseline for the P509 comparison. Its archived before/after replay improved 29 of 30 affected footways with identical coverage at all 13,418 probes. The full-campus scripted Roblox Studio preview confirmed scale and orientation. Flicker cleared at two of the three inspected junctions, with visible overlap remaining at `w31146009`. The archived P508 campus and ruler still await the standard File → Import check. [Frozen digests](research/checkpoint/service-replay-digests.json) · [Studio views](worldblox-p508-replay/build/p508-live-studio/full-campus-studio-camera-shifts.jpg)

The P516 comparisons use matched cameras and the exported tile geometry. [Campanile](research/progress-images/figures/p516-campanile.jpg) · [Wheeler Hall](research/progress-images/figures/p516-wheeler.jpg) · [Memorial Glade](research/progress-images/figures/p516-memorial-glade.jpg) · [Donner Lab](research/progress-images/figures/p516-donner.jpg)

## Next Studio check

The combined P509 campus first integrated the rebuilt South Hall landmark. Its roof and held-out photo grades match Mohammed's recorded results. The placement check verifies that the 58-part landmark replaced the 22 original South Hall meshes while preserving the other 1,024 P509 meshes. [P509 placement receipt](build/berkeley-p509-south-hall/campus-with-south-hall.json)

The standard import of the combined campus in Studio `0.749.0.7491426` measured **5,593.35 × 2,893.77 studs** horizontally. All 1,082 mesh parts were anchored, and all 58 detailed South Hall parts were present. The pavement boundary stayed visually stable across three sampled camera poses at each saved P509 site. The separate ruler import remains unchecked. [Studio import observation](build/berkeley-p509-south-hall/studio-import-observation.json) · [South Hall in Studio](build/berkeley-p509-south-hall/studio-south-hall-entrance.jpg) · [Pavement views](build/berkeley-p509-south-hall/studio-p509-pavement-views.jpg)

In Play Solo, the avatar completed short routes at Oxford Lane, Frank Schlessinger Way, University House Way, and the exterior approach to South Hall. Each segment started near its saved view. [Playtest receipt](build/berkeley-p509-south-hall/studio-pavement-playtest.json)

For the P516 review's next GLB import, restore Sather Gate and its surveyed bridge, then check a continuous walk from Sproul Plaza through the gate. The audit found the gate missing and measured about 4 m of paved deck at three sections. The earlier research replay includes the gate and a surveyed 17.35 m deck. The audit also flagged covered routes at Evans and Hildebrand and mapped stair samples below terrain. [Audit measurements](research/berkeley/p516-review.json) · [Gate and bridge research](research/TRIALS.md#additional-static-exterior-coverage)

The local P510 tile preview in Studio confirmed that the large flickering fragments at `w31146009` disappeared from all three sampled camera positions. [Matched Studio views](build/berkeley-p510-paved-joins/studio-junction-comparison.jpg)

To repeat the check:

1. In a blank Baseplate, use **File → Import** for the combined campus and its 28 m ruler. Select **Meter**, enable **Anchored** and **Add to Workspace**, and disable **Merge Meshes** and **Upload to Roblox**. Use the original P509 GLB for a replay of the P509 pavement grade.
2. Use the [Studio readback](scripts/studio_check.luau) to confirm the campus is upright and approximately **5,593.3 × 2,893.8 studs** horizontally. Check that the 28 m ruler measures **100 studs** along its long axis.
3. Inspect South Hall's placement and materials, then check the three P509 viewpoints at walking height, starting with University House Way. The [saved camera positions and diagnostic counts](build/berkeley-p509/camera-comparison/readback.json) come from software projections of the exported meshes. Record what Studio actually shows in the [trial ledger](research/TRIALS.md).

## P508 checkpoint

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

The detailed campus and city build script also needs Fiona. Install it with `python -m pip install fiona` before running the native streetscape recipe.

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

## Replay the P509 comparison

Use the existing P509 export if it is available and start at the verification command. For an exact rebuild, run the first command from the P509 compiler revision `1bac042` with the matching Berkeley inputs in `.cache/`. Run the verification and grading commands from the handoff branch using the generated P509 output path. The grading command assumes the replay archive is unpacked under `worldblox-p508-replay/`.

```sh
python -m worldblox.build --regional-evidence --output build/berkeley-p509
python -m worldblox.verify build/berkeley-p509
python research/transfer/path-junctions/grade_service_vertex_replay.py \
  worldblox-p508-replay/build/service-replay-after build/berkeley-p509 \
  build/berkeley-p509/grade-vs-p508.json --cache worldblox-p508-replay/.cache
```

To reproduce the original P508 before/after trial, read its instructions with `git show fd18f0e:HANDOFF.md` and run the recipe from that revision in a separate checkout.

For the worldwide generation path, omit `--regional-evidence`. For agent research, use the [separate search instructions](README.md#run-the-agents). The Arnis comparison used richer inputs for Worldblox and measured roof heights on common hits. It cannot isolate the benefit of agents or establish whole-campus street-level accuracy.

## Replay the P516 review package

The replay requires the local P512 tile package, the P511 combined GLB and the matching map and survey caches. A fresh clone includes the scripts, [input and output checksums](research/berkeley/p516-review.json), and comparison images. Obtain the intermediate packages and cache from the verified workstation or a shared copy before running the commands. The P511/P512 inputs carry the two fitted path patches and detailed South Hall placement.

```sh
PYTHONPATH=. python research/berkeley/landmark_details.py build/berkeley-p512-footway-joins build/berkeley-p511-south-hall/campus-with-south-hall.glb build/replay-landmarks build/replay-landmark-combined/campus-with-south-hall.glb
PYTHONPATH=. python research/berkeley/ground_texture_replay.py build/replay-landmarks build/replay-landmark-combined/campus-with-south-hall.glb build/replay-ground
PYTHONPATH=. python research/berkeley/parallel_paving.py build/replay-ground build/replay-campus --composite build/replay-ground/campus-with-south-hall.glb
python -m worldblox.verify build/replay-campus
```

For a fresh regional compile, `--ground-detail` enables the same vegetation texture pass. The underlying aerial source remains 0.6 m per pixel. The Campanile and Wheeler detail and the Donner boundary are Berkeley-specific replays. The base manifest records registered imagery for one of 402 building pieces. Wheeler's other elevations, its roof and the surrounding generic building shells still need additional evidence and detail.
