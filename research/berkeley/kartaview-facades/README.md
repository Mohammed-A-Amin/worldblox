# F24 · Can existing drive-by photos measure façades on the Berkeley grid?

The geometry-only campus shortlist selected three street sequences near Delta Kappa Epsilon and two near Donner Laboratory. Before inspecting pixels, we froze each anchor plus its two preceding and following frames. For each building we reconstructed from 2018 and reserved the entire 2019 capture for independent localization. Five excerpts use four unique sequences because one 2018 trip passed both buildings. KartaView reports the same contributor account and Waylens device label on all four sequences. [Split and source metadata](split.json) · [Sequence credits and measurements](results.json) · [KartaView photo API](https://kartaview.org/doc/photos) · [Source terms](https://kartaview.org/terms)

| What the fixed views measured | Delta Kappa Epsilon | Donner Laboratory |
| --- | ---: | ---: |
| Construction / reserved photos | 10 / 5 | 5 / 5 |
| Matched pairs within individual sequences | 30 / 30 | 20 / 20 |
| Matched pairs across the two 2018 sequences | 0 / 25 | One 2018 sequence |
| Matched pairs across the two years | 0 / 50 | 25 / 25 |
| Largest cross-year inlier count | 0 | 87 |
| Reconstructed construction cameras / 3D points | 0 / 0 | 0 / 0 |
| Verified façade window or door positions | 0 | 0 |

A pair counts with at least 15 geometrically verified whole-image feature matches. The 2018 reconstruction used the existing CPU COLMAP 4.2.1 pipeline, 2,000 pixel maximum extraction dimension, exhaustive matching, seed 42 and a minimum component size of three. Neither site produced a sparse component. This left no 3D points against which to estimate a reserved camera pose. We copied each fitted feature database and compared the new 2019 images to the 2018 frames for the two-view diagnostic. The camera mapping stage never read the 2019 images. At Donner 23 of the cross-year pairs had an uncalibrated two-view solution and two had a planar-or-panoramic solution. [Exact source fitter](../../../tools/reconstruct_views.py) · [Fit and every candidate pair](results.json) · [COLMAP tutorial](https://colmap.github.io/tutorial.html)

**What was visible.** The first Delta sequence looks into an intersection. A pedestrian crosses the road during the five frames. Its estimated 6.8 m camera span is smaller than the reported 9.5–9.7 m GPS accuracy. The second 2018 camera views a tree-lined roadway, while the 2019 camera faces façades across the intersection. Trees obscure portions of those façades. The other two Delta sequences span 28.5 m and 18.2 m. The Donner sequences look down the same road, with distinctive buildings, trees and street geometry in both years. Trees and shadow interrupt the façades on the right and views of the structures on the left are partial. The estimated spans are 38.2 m and 35.5 m. GPS accuracy ranges from 9.1 to 18.2 m there. Neither building had matched controls identifying an opening on a particular mapped wall. These visual observations come from reviewing all 25 images in their original sequence order. [Direct Delta anchor](https://api.kartaview.org/2.0/photo/556857582) · [Direct Donner anchor](https://api.kartaview.org/2.0/photo/332130133)

**Source images.** The fetch obtained 22 full 3072 × 1728 processed images. Three Donner originals returned server errors and timed out on the alternative storage URL. Their corresponding 1280 × 720 KartaView large previews succeeded. Total image bytes were 20,362,758. The receipt retains both failure rounds, actual source URL, dimensions, SHA-1, and SHA-256 per successful photo. The cached photos and private review sheets live outside version control. There were no site-specific mesh edits or LLM API calls in this experiment. [Retrieval receipt](retrieval.json)

To replay, install Worldblox and its `photogrammetry` extra and run from the project root. The fetch checks successful cached files and restores a missing image only from its recorded URL with the expected digest. Use new build directories for new COLMAP runs. If the hashed cache is unavailable, keep the previous retrieval manifest and compare new photo digests before interpreting a new run as a replay.

```sh
export PYTHONPATH=.
python research/berkeley/kartaview-facades/freeze_split.py
python research/berkeley/kartaview-facades/fetch.py
for feature in w24026114 w312181848; do
  run_dir="build/kartaview-replay/$feature"
  python research/berkeley/kartaview-facades/sparse_fit.py "$feature" "$run_dir"
  python research/berkeley/kartaview-facades/cross_session.py "$feature" "$run_dir"
done
python research/berkeley/kartaview-facades/contact.py
```
