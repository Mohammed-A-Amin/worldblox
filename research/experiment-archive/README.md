# Archived experiment scripts

This directory preserves 619 distinct source files from the local Worldblox build tree. They cover 624 original paths. The team used these scripts to work on individual buildings, inspect geometry, compare exports and grade experiments. The main generator lives in [worldblox](../../worldblox). Its supported commands are in the [project README](../../README.md).

| Start here | What was tested |
| --- | --- |
| [Berkeley area reviews](berkeley-campus-detail/area-reviews) | Footprints, terrain, stairs, entries, roofs and collisions. Each folder keeps the name of the original case or review area. |
| [Arnis coverage measurement](berkeley-arnis/measure_coverage.py) | Reads the native Arnis manifest and Worldblox export to measure how much of the selected map each one covers. |
| [Matched camera views](berkeley-campus-detail/export_matched_views.py) | Decodes the campus export and reconstructs the camera views used to compare building details. |
| [San Francisco](sf-city-work) | Checks bridge and terrain support, clipped frontages, packed meshes and the Financial District showcase. |
| [ETH3D façade replay](eth3d-facade) | Places image labels and compares a reconstruction with the selected observations. |

[sources.tsv](sources.tsv) maps each original repository-relative path to its archived copy and SHA-256. Identical scripts share one stored copy. Five historical test modules have different archive filenames so the normal project test run only collects current tests. The index preserves their original names.

These are historical working scripts. Some read other files relative to the original script and some write to the build directories they inspect. For a replay, use a disposable project checkout, place the scripts at the paths in the index and supply the inputs named in the selected script. Those inputs can include specific cached map responses, survey tiles, packed Roblox places and earlier result manifests. Several scripts need Blender, Roblox Studio or a platform-specific PDF renderer. The archived sources were checked against their originals by hash. The historical experiments were not rerun as a batch.

Downloaded libraries, generated per-export launchers, temporary Studio controls, copied compiler snapshots, incomplete scratch code and large build outputs were left out. The [report checks](../report-checks) and [Jev evaluation](../transfer/san-francisco/jev-evaluation) have runnable entry points for specific published results.
