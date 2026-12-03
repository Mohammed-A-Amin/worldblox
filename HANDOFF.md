# Worldblox teammate handoff

Updated December 3, 2026. Start with **P509**, the latest generated and graded Berkeley campus. The generator change is in commit `1bac042` on `codex/p509-service-road-junctions`. The current milestone covers exterior generation at walking distance.

## What to open

- [Project report and image gallery](WORLDBLOX.md) for the actual results, sources, baselines and failures. The report images in `research/progress-images/` ship in Git.
- [Trial ledger](research/TRIALS.md) for individual decisions. Search P485 for the multi-path fit, P501 for the failed Hearst window placement, and P505–509 for the paving repair and campus checks.
- [Compiler](worldblox/build.py), [road and scenery geometry](worldblox/mapdata.py), [mesh verifier](worldblox/verify.py) and [tests](tests) for implementation. [Plan](PLAN.md) records the wider research agenda.
- [Repo skill](.agents/skills/worldblox-generator/SKILL.md) for the experiment workflow. In Codex open this checkout and invoke `$worldblox-generator`. An agent without skill discovery can read the file directly.

## Latest campus and baseline

- **P509** is the current campus for development and Studio review. P509 extends the P508 rule to inferred footways that end at a mapped point partway along an eligible service road. The rule preserves explicit surface tags, marked crossings and grade separations. The regional export passed verification across all 66 tiles and 115 terrain edges with zero detected topology defects. The generator integration passed 169 tests. All 72 affected footways improved in the replay, with near-coplanar overlap down from 35,223 to 560 at 62,172 probes, identical pavement coverage, and a maximum top-height change below 0.007 mm. The matched University House Way diagnostic went from 24,195 marked pixels to 27. [Local campus GLB](build/berkeley-p509/campus.glb) · [Verification](build/berkeley-p509/verification.json) · [Pavement grade](build/berkeley-p509/grade-vs-p508.json) · [Before-and-after view](build/berkeley-p509/camera-comparison/w1377087127.png)
- **P508** is the frozen baseline for the P509 comparison. Its archived before/after replay improved 29 of 30 affected footways with identical coverage at all 13,418 probes. The full-campus scripted Roblox Studio preview confirmed scale and orientation. Flicker cleared at two of the three inspected junctions, with visible overlap remaining at `w31146009`. The archived P508 campus and ruler still await the standard File → Import check. [Frozen digests](research/checkpoint/service-replay-digests.json) · [Studio views](worldblox-p508-replay/build/p508-live-studio/full-campus-studio-camera-shifts.jpg)

## Next Studio check

Use the [combined P509 campus with South Hall](build/berkeley-p509-south-hall/campus-with-south-hall.glb) for the demo. The rebuilt landmark has the same recorded roof and held-out photo grades as the original, with a different file checksum. The [placement receipt](build/berkeley-p509-south-hall/campus-with-south-hall.json) verifies that the 58-part landmark replaced the 22 original South Hall meshes and the other 1,024 P509 meshes were preserved. The export has zero glTF errors and the same 14 shading warnings as the P509 base.

1. In a blank Baseplate, use **File → Import** for the combined campus and P509's `build/berkeley-p509/scale-28m.glb`. Select **Meter**, enable **Anchored** and **Add to Workspace**, and disable **Merge Meshes** and **Upload to Roblox**. Use the original P509 GLB for a replay of the pavement grade.
2. Use the [Studio readback](scripts/studio_check.luau) to confirm the campus is upright and approximately **5,593.3 × 2,893.8 studs** horizontally. Check that the 28 m ruler measures **100 studs** along its long axis.
3. Inspect South Hall's placement and materials, then check the three P509 viewpoints at walking height, starting with University House Way. The [saved camera positions and diagnostic counts](build/berkeley-p509/camera-comparison/readback.json) come from software projections of the exported meshes. Record what Studio actually shows in the [trial ledger](research/TRIALS.md).

## Start from a fresh clone

Use Python 3.12 and run from the repo root. No model API key is needed for the procedural generator or this replay.

```sh
git clone --branch codex/p509-service-road-junctions https://github.com/Mohammed-A-Amin/worldblox.git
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

The private repo requires GitHub access. Generated GLBs and the raw GIS cache are local artifacts. The local evidence links above need the corresponding build folders. The [P508 replay archive](https://github.com/Mohammed-A-Amin/worldblox/releases/download/p508-berkeley-replay/worldblox-p508-replay.zip) supplies both archived exports and their two OpenStreetMap responses. The P509 regional build also requires the matching survey and aerial inputs. Compare the `sources.json` files and recorded hashes for an exact replay.

## Replay the P509 comparison

Use the existing P509 export if it is available and start at the verification command. For a fresh build, stage the frozen Berkeley inputs in `.cache/` and use an unused output directory consistently in all three commands. The grading command assumes the replay archive is unpacked under `worldblox-p508-replay/`.

```sh
python -m worldblox.build --regional-evidence --output build/berkeley-p509
python -m worldblox.verify build/berkeley-p509
python research/transfer/path-junctions/grade_service_vertex_replay.py \
  worldblox-p508-replay/build/service-replay-after build/berkeley-p509 \
  build/berkeley-p509/grade-vs-p508.json --cache worldblox-p508-replay/.cache
```

To reproduce the original P508 before/after trial, read its instructions with `git show fd18f0e:HANDOFF.md` and run the recipe from that revision in a separate checkout.

For the worldwide generation path, omit `--regional-evidence`. For agent research, use the [separate search instructions](README.md#run-the-agents). The Arnis comparison used richer inputs for Worldblox and measured roof heights on common hits. It cannot isolate the benefit of agents or establish whole-campus street-level accuracy.
