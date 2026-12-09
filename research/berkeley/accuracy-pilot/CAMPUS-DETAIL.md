# Detailed native Berkeley campus

The build uses Rohit Raman's native streetscape compiler from `f561562` on the merged P516 base `6daeeb0`. It retains the original 66-tile area, metric origin and scale of 0.28 m per stud. The native package contains geometry, textures, reusable facade meshes and their placements.

## What the source evidence supports

- **Buildings.** The base compiler uses the frozen map and airborne survey for footprint, elevation and roof shape. The wall pass fits sustained exterior projections from the construction survey and checks the packed surfaces against older returns. Windows and most doors still use the native wall fitter and procedural kit geometry. [Wall evidence protocol](../wall-observability/protocol.json) · [Native pipeline](../../transfer/studio-benchmark/native-parity/README.md)
- **Landmarks.** South Hall uses the existing 58-mesh reconstruction. The native replay checks its source checksum and exact placement frame. Wheeler gets the documented south frontage and keeps its other elevations from the base generator. The Campanile uses the registered clock tower and spire work. [South Hall photo evaluation](../south-hall/photo-evaluation.md) · [P516 landmark evidence](../p516-review.json)
- **Paths.** The survey fixes restore the Sather Road Bridge, reconstruct the Sather Gate central span and piers, and fit the two mapped Wickson approaches to one measured deck. The crossing check samples the shipped triangles and collision geometry. [Crossing recipe and scope](SURVEYED-CROSSINGS.md)
- **Vegetation and outdoors.** Keep existing mapped trees, groves, fixtures and surfaces. Grow extra crowns only where survey height and near-infrared imagery both indicate foliage. Preserve route clearance, building exclusions and known trunks. A canopy return estimates coverage and height. Species, individual branch shape and most trunk centers remain estimates. [Measured canopy methods](../path-canopy/README.md)

## Reproduce the native place

From the repository root with Python 3.12, the project dependencies and Fiona installed, use the frozen Berkeley source cache and a new output folder.

```sh
PYTHONPATH=. python research/berkeley/accuracy-pilot/rebuild_campus.py build/berkeley-detail-replay \
  --art-directed --facade-detail --campus-refinement --campus-studio --streetscape \
  --roof-guides build/berkeley-native-8986488-roof-arrays \
  --wall-observations build/wall-observability --campus-detail-replay build
```

The replay needs the prepared South Hall asset, the path and gate survey crops, and the matching Berkeley map, NAIP and LiDAR caches. The [handoff](../../../HANDOFF.md), [wall ledger](../../TRIALS.md) and [crossing recipe](SURVEYED-CROSSINGS.md) document source preparation. The place's generation receipt records its checksum. `audit_native_campus.py` reads the packed place and grades independently sampled historic roof points on the same ground coordinates.

## Photo and area review

The public catalogue covers all mapped feature IDs, including surrounding buildings inside the campus rectangle. A university directory match is a visual reference. A nearby camera is a search lead. Registered imagery with known wall orientation supports geometry. Keep the photo date, view, source and permission attached to each observation.

The 20 geographic reviews cover all 66 tiles. Four additional photo searches address missing references by quadrant. Building parts and their parent records point to the same physical structure where the original map groups them. The generated campus and renderer comparisons can be inspected entirely offline.
