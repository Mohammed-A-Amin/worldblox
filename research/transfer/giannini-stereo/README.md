# W10 · Does Berkeley’s stereo method recover measured geometry on another building?

**Yes for some gaps, with a measurable cost in false surfaces.** We ran the fixed Berkeley method on a 12 × 8 m wall in ETH3D’s separate *facade* scene. It added 8.60 m² of surface without human annotations or parameter changes. Two terrestrial scanners independently placed roughly two-thirds of the newly covered reference cells within 5 cm of the real surface. From scanner 3, the guarded addition also blocked 309 previously clear beams. This is evidence for proposing measured façade details and for retaining an independent free-space check before accepting them. [Frozen constructor](PLAN.md) · [Independent evaluation protocol](grade-protocol.md)

## What transferred unchanged

An earlier photo-only detector and geometric fit had located an opening on this wall. W10 selected the lowest accepted opening index from the first F32 fold in advance, centered the fixed patch on it and used the published metric cameras. No scanner supplied the wall plane, initial points, local depths, stereo search bounds or guard endpoints. ETH3D identifies its released sparse keypoint matches as computed from images only. Its camera registration and the evaluators’ scanners share the benchmark coordinate frame. The team had used this scene for earlier studies, so this measures transfer of the frozen Berkeley method on a familiar benchmark. [Original photo-only construction](../eth3d-facade/a-sparse.json) · [Numeric frame](frame.json) · [ETH3D data format](https://www.eth3d.net/documentation)

The original W06 thresholds converted 2,951 construction tracks into the **2,946-triangle sparse baseline**. The Berkeley pair selector picked 11 images in 12 pairs from a budget of 29. The same four-view patch agreement, calibrated camera projection, 5 cm XY/depth sampling and confidence tests proposed 9,395 additional real triangles in sparse gaps. The original 25 cm source-ray guard removed 180. After reopening, all 2,946 original triangles were identical and the remaining **9,215 added triangles** crossed none of the 232,033 previously clear construction rays. Construction plus filtering took about ten seconds on this workstation, with the photos and camera solution already on disk. The first trial and independent replay produced identical hashes for every GLB. [Construction and mesh hashes](construction.json) · [Berkeley method and settings](../../berkeley/giannini-depth/PLAN.md)

## Independent physical accuracy

The independent grader reopened the same metric exports for both stations. Each station contributed its own fixed set of scanner-observed 4 cm cells. The depth test counts an intersection within 5 cm, using the full observed denominator even when a mesh is missing. The beam test asks whether a triangle blocks a measured line of sight more than 8 cm before its return. The station counts remain separate because their views and visibility differ. [Station 2 results](scanner2-grade.json) · [Station 3 results](scanner3-grade.json)

| ETH3D laser station | Correct depths, flat plane | Correct depths, sparse | Correct depths, guarded | Newly covered, correct / total | Premature beam hits, sparse → guarded |
|---|---:|---:|---:|---:|---:|
| Station 2 | 2,070 / 6,801 | 3,105 / 6,801 | 3,786 / 6,801 | 681 / 1,013 | 24 → 26 / 1,387 |
| Station 3 | 15,504 / 23,450 | 14,340 / 23,450 | 15,739 / 23,450 | 1,399 / 2,099 | 187 → 496 / 15,959 |

The sparse surface retained all previously correct depth cells at both stations. Station 3 found 700 new cells with errors larger than 5 cm. Its unobstructed measured beams were a stronger failure signal than the construction tracks: the guard reduced unguarded beam blockages from 528 to 496, leaving a net increase of 309 against sparse. Scanner 2 still had 1,789 cells with no guarded surface; scanner 3 had 3,703. Neither laser station contributed construction observations.

## Camera evidence and coverage

The wall-normal area increased from **42.03 to 50.64 m² out of 96 m²**. On 626 pooled withheld photo-track sites, coverage rose from 527 to 562, hits within 5 cm from 406 to 430, and hits within 25 cm from 516 to 547. A full flat plane had 339/626 within 5 cm. The 35 newly covered sites had mean error 8.5 cm. The two F32 reserved images were explicitly excluded from the image pool and guard. Only one could see held patch tracks: 161 rays from DSC_0348 and zero from DSC_0328. Hits within 25 cm rose from 138 to 145, with one premature ray for both meshes. This sparse same-capture check missed the much greater obstruction visible to scanner 3. The released SfM tracks and camera solution were precomputed from the full photo acquisition. [Photo and area counts](photo-grade.json)

## Replay and data terms

Use the repository geometry/vision environment, the ETH3D *facade* undistorted training files extracted in `build/eth3d-facade/facade`, and the existing F32 source proposal. The constructor needs PyCOLMAP 4.2.1 and Embreex 4.4.0.post1. Native geometries live under `build/giannini-stereo-transfer/` and the guarded export is `guarded.glb`. [Construction source](run_transfer.py) · [ETH3D official download](https://www.eth3d.net/datasets)

```sh
export PYTHONPATH=.
study=research/transfer/giannini-stereo
python "$study/frame.py"
PYTHONPATH=".:/tmp/worldblox-giannini-embree" python "$study/run_transfer.py"
python "$study/grade_photo.py"
for station in 2 3; do
  python "$study/grade.py" prepare --station "$station"
  python "$study/grade.py" evaluate --station "$station"
done
```

The direct image downloads, source tracks and measured scanner geometry are from Thomas Schöps and the ETH3D benchmark authors, published under CC BY-NC-SA 4.0. Outputs here were generated for local research. An equivalent calibrated multi-view photo set, visible texture, and reliable positioning remain prerequisites for applying this method to another location. [ETH3D license and attribution](https://www.eth3d.net/) · [License terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)
