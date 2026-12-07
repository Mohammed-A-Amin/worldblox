# Roblox-native build parity

The city compiler passes prepared geometry directly to the Roblox MeshPart package. Terrain and building shells stay in memory. Both new place directories are free of GLB and glTF files. Berkeley's 293 roof guides were rebuilt from the frozen Roofer CityJSON into NPZ arrays. All 293 matched the indexed vertices and faces of the old guides exactly. Fremont uses the same map and global elevation snapshots as its reference.

The benchmark reopened the actual Roblox place XML and decoded the geometry and texture data. Every triangle, position, normal, UV, vertex color, texture pixel, collision setting, facade placement, saved camera, and spawn configuration matched the frozen Studio references. The same mapped-route, facade support, recess, doorway, roof-shape, stair, and landmark results replayed. Kit names are compared by name because the runtime uses them as dictionary keys. Facade placement order stays exact.

| City | Mesh chunks | Packed triangles | Images | Facade modules | Bounds delta |
|---|---:|---:|---:|---:|---:|
| Berkeley | 5,470 | 1,741,697 | 145 | 41,019 | 0.0 studs |
| Fremont | 7,482 | 1,169,127 | 124 | 32,392 | 0.0 studs |

[Berkeley parity receipt](berkeley-parity.json) · [Fremont parity receipt](fremont-parity.json) · [Roof guide parity](Roof%20evidence%20parity.json) · [Frozen references](Frozen%20inputs.json)

## Studio readback

Fremont loaded all 72 tiles and 32,392 facade modules. The world contained 7,465 assembly MeshParts after the runtime extracted the reusable templates. All nine collision probes hit. Sampled roof, wall, and terrain chunks reopened with the expected triangle counts. The sampled terrain image matched all packed pixels. The live bounds difference from the packaged manifest was approximately 0.00052 studs. [Fremont readback](Fremont%20Studio%20readback.json)

Berkeley loaded all 66 tiles and 41,019 facade modules. The world contained 5,450 assembly MeshParts after extracting the reusable templates. Studio verified the collision setting on every assembly MeshPart and hit all three walkway probes at Sproul Plaza, Hearst and Giannini, and Telegraph and Bancroft. Sampled roof, wall, and terrain chunks reopened with the expected triangle counts, and the sampled terrain image matched all packed pixels. The live bounds difference from the packaged manifest was approximately 0.00014 studs. [Berkeley readback](Berkeley%20Studio%20readback.json) · [Studio viewport](Berkeley%20Studio%20viewport.jpg)

## Replay

Compile from the repository root with the pinned source cache and fresh output directories. The frozen-input receipt names the reference packages expected under `build/`. The generated Studio places, source caches, and Roofer outputs are local build artifacts.

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/map_lidar_roofs.py \
  build/berkeley-art-directed/dense-roof-guides build/berkeley-roof-arrays
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/berkeley-native-replay \
  --art-directed --facade-detail --campus-refinement --campus-studio --streetscape \
  --roof-guides build/berkeley-roof-arrays
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/fremont-native-replay \
  --city-profile worldblox/data/cities/fremont-downtown.json --streetscape
mkdir -p build/native-pipeline-parity
cp 'research/transfer/studio-benchmark/native-parity/Frozen inputs.json' build/native-pipeline-parity/
PYTHONPATH=. python research/berkeley/accuracy-pilot/benchmark_native.py \
  'build/native-pipeline-parity/Frozen inputs.json' berkeley build/berkeley-native-replay
PYTHONPATH=. python research/berkeley/accuracy-pilot/benchmark_native.py \
  'build/native-pipeline-parity/Frozen inputs.json' fremont build/fremont-native-replay
```

A four-tile real-data selection also passed through the standalone `worldblox.build --roblox-native` entry point. The compiler test explicitly disables the GLB writer during a native build. The `tests/` suite passed 180 tests and skipped two. Repository-wide collection requires additional research dependencies and module paths.
