# Independent City3D run

Built the Berkeley control from the [official City3D source](https://github.com/tudelft3d/City3D/tree/4e91afb85b7678ea34d6c1346e42f91264b42ba0) with the upstream default open-source SCIP solver. The unmodified `CLI_Example_1` uses its fixed demo paths `data/002.ply`, `data/002_footprint.obj` and `data/002_result.obj`. Only the sample input files in the temporary checkout were replaced. The run used macOS arm64, Apple Clang, CMake/Ninja, CGAL 5.6.1, Boost 1.86.0, and OpenCV 4.13.0 in an isolated prefix. Apple Clang needed the SDK `usr/include/c++/v1` standard library include path and `-fdelayed-template-parsing` on the method target to compile CGAL 5.6.1.

Input selection used the 11 frozen eastern test building IDs and their unmodified OSM outer rings. All 11 are simple polygons without courtyard holes. The source was the development flight `CA_AlamedaCo_3_2021`; the independent 2018 proxy remained reserved for evaluation. A 4 m halo around these polygons selected 207 EPT files and 1,912,529 non-withheld LiDAR returns from LAS classes 0–6, 8, 9, and 17. Their 0.45 m cubic voxel centroids produced 196,987 points in metric east, north, and source elevation. The CLI used its default roof extraction settings and SCIP. The assembly completed, loaded the inputs, segmented the buildings and started reconstruction. At the four-minute setup and run checkpoint, the solver was still running and there was no scored City3D output.

## Timed outcomes

| Control | Raw returns | 0.45 m centroids | Outcome |
| --- | ---: | ---: | --- |
| All 11 frozen buildings | 1,912,529 | 196,987 | The aggregate exceeded its seven-minute inference limit. The watchdog observed 424 s elapsed and terminated the child. |
| One frozen building (`w267565292`, 128.21 m²) | 77,276 | 6,916 | Preselected the smallest original OSM footprint with at least 40 primary-flight points. The process exceeded its five-minute inference limit and was terminated when the watchdog observed 430 s elapsed. |

Both runs entered the SCIP reconstruction step. The aggregate process was sampled in `SCIPsolve`, `SCIPsolveCIP` and `SCIPlpSolveAndEval`. Neither process emitted `002_result.obj`. The simplified 2D footprint in `002_TEMP` is an intermediate file. Roof error and mesh coverage therefore have no measured values for City3D. Scheduling and watchdog startup mean actual elapsed time can exceed the requested cap. These results characterize this build and input preparation only.

## Reproduction

Run the following in the Worldblox checkout with the Berkeley source cache populated and frozen policy available. The `prepare` helper writes to a fresh output directory. Copy the pair it produces into the official disposable City3D checkout's `data` directory, preserving the expected file names. Keep the bundled sample data elsewhere. The independent single-building run used a separately linked copy of the identical CLI with its `CITY3D_ROOT_DIR` pointing at a different input/output directory. The parameters and algorithm are identical for the two controls.

```sh
python -m scripts.prepare_city3d --out /tmp/city3d-all-inputs
python -m scripts.prepare_city3d --smallest --out /tmp/city3d-single-inputs
```

Build with CMake/Ninja, the `CLI_Example_1` target, and the open-source SCIP supplied with City3D. The upstream README names its C++ dependencies. `CLI_Example_1` loads `002.ply` and `002_footprint.obj` and attempts to write `002_result.obj`. With an actual native OBJ, the script below reads the result in its metric east/north/elevation frame and triangulates concave OBJ faces using earcut. It reports paired absolute roof-height error against the frozen independent flight and separate coverage for each system. Use `--feature w267565292` for the single-building output.

```sh
python -m scripts.compare_city3d --obj /path/to/City3D/data/002_result.obj --out /tmp/city3d-scores.json
```
