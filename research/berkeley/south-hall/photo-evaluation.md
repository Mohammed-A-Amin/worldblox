# South Hall’s independent street-level check

HOUYIMIN photographed South Hall from the east on August 17, 2018. The photo shows a long section of the east facade, the principal entrance, the mansard and an end chimney. This capture was reserved before building the detailed model. Daderot's two November 2013 images were among the construction inputs. The experiment used the 2018 image to locate the test camera and to measure both finished GLBs. Its pixels do not appear in the exported assets. [2018 reference, HOUYIMIN, CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:South_Hall_at_UC_Berkeley.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0/) · [2013 construction observations](../../../worldblox/data/facades/README.md)

| Observable in the 1,000-pixel-wide photo | Campus baseline | Detailed exterior |
| --- | ---: | ---: |
| Columns with a projected building silhouette | 51/51 | 51/51 |
| Median absolute roofline error | 15 px | 2 px |
| 90th-percentile absolute roofline error | 31 px | 8 px |
| Visible facade-window probes hitting a modeled opening | 11/16 | 14/16 |
| Visible dormer-pane probes hitting modeled glazing | 0/8 | 3/8 |
| Solid masonry or roof probes landing outside an opening | 12/12 | 12/12 |

The reference geometry for the camera is the existing east-wall plane. Fifteen pairs of wall landmarks were picked across both photographs. The 2013 coordinates were mapped into meters with the original registration. OpenCV fitted the 2018 camera to those points with the recorded 26 mm equivalent focal length. The median wall-control reprojection error was 2.87 px and the 90th percentile was 7.07 px. This uncertainty limits comparisons with small pixel differences. The roofline and evaluation pixels were excluded from the camera fit. One wall-opening test landing on glass and the corresponding control targeting the top or bottom of that opening are nearby observations of the same facade. [OpenCV pose estimation](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) · [Frozen reference pixels and file identity](heldout-2018.json)

For the skyline, 51 fixed columns eight pixels apart cover the central roof and end chimney. A blue-sky mask and a 5-pixel-wide, 7-pixel-high morphological opening suppress thin crestwork. The reference points were visually checked against the photograph before rendering the candidates. The scorer rasterizes actual exported triangles and applies the same morphological opening. For the aperture test, the evaluator picked 16 points on wall windows, eight on dormer panes and 12 on solid wall or roof. Rays from the held-out camera are assigned to their first exported mesh. A picture of a window on a generic masonry face earns no geometric match. The baseline merges measured frames and panes. Of the candidate's 14 facade-window matches, 12 hit glazing, one a sash and one a blind. Five dormer rays hit wood or stone. Those gaps remain visible even though the roof silhouette registers more closely.

The source shows only part of the exterior. The four model views inspect the mesh from different directions. They provide no independent accuracy estimate for the north, south or west walls. The scores also leave color, weathering, glazing reflections, hidden depth and current condition ungraded. In 2020–21 Berkeley restored roof shingles, flashing, wood cornices, masonry, dormers and the east portico. The 2018 image predates that work. A repeat run on this same photo after seeing its errors can establish a regression check. A new photo session would be needed for another blind comparison. [Berkeley's restoration photographs and account](https://news.berkeley.edu/2021/03/01/spring-semester-2021-pandemic-era-berkeley-in-40-photos/)

The final build reproduced the first blind candidate’s scores. Its SHA-256 is `24b243aff1d3c027f4ec7ccfc54822d403e4a3568120150bf2cfdc26020996ef`. The [result record](photo-results.json) includes both candidate hashes, the baseline hash and the frozen reference identity.

## Reproduce

Run from the repository root with the generator dependencies and OpenCV. The generator produces both building-only GLBs and their common origin. The grade command uses the checked-in reference coordinates without downloading the photograph. Supplying the optional `--photo` path verifies the original file's digest and produces an attributed overlay. The photo comparison and four exterior views are local artifacts under `build/south-hall-final/`.

```sh
python scripts/grade_south_hall.py build/south-hall-final/baseline.glb build/south-hall-final/manifest.json build/south-hall-final/baseline.json
python scripts/grade_south_hall.py build/south-hall-final/south-hall.glb build/south-hall-final/manifest.json build/south-hall-final/candidate.json
blender -b -P scripts/render_south_hall.py -- build/south-hall-final/baseline.glb build/south-hall-final/baseline.json build/south-hall-final/baseline-views --only-camera
blender -b -P scripts/render_south_hall.py -- build/south-hall-final/south-hall.glb build/south-hall-final/candidate.json build/south-hall-final/views
python research/berkeley/south-hall/make_panels.py build/south-hall-final --photo build/south-hall-grade/heldout-2018.jpg
```

The renderer sets both models into the same photographic camera, using their GLB materials and a neutral display plane at the surveyed entrance grade. Additional viewpoints show the full front and near entrance from 1.65 m above grade, as well as the four sides and roof. The camera has no fitted lighting, lens distortion or exposure model. The renders permit direct visual comparison under a shared synthetic light.
