# South Hall exterior observations

The three JSON files and a cropped CC0-derived texture record the assisted image-to-mesh reconstruction of the central east wall of South Hall (OSM way 24024509). The controls file pins the source files, human-readable annotations and map coordinates. The segments file contains pixel contours and box scores. The observations file contains accepted contours in meters and registration diagnostics. The generator reads the observations file and its wall texture.

The source photographs are two views by Daderot from one November 2013 session, both published under CC0. They show only part of the exterior. The map provides the wall direction and two projecting wing divisions. The projected wing stations and the EXIF focal length constrain a rectangular wall plane. The ground datum uses a photographed grade reference and the survey terrain. The annotated rectangle, grade reference and map correspondences were chosen by an agent inspecting the photographs, footprint and LiDAR. [Front view](https://commons.wikimedia.org/wiki/File:South_Hall_-_University_of_California,_Berkeley_-_DSC04888.JPG) · [Oblique view](https://commons.wikimedia.org/wiki/File:South_Hall_-_University_of_California,_Berkeley_-_DSC04885.JPG) · [Mapped footprint](https://www.openstreetmap.org/way/24024509)

Grounding DINO detects candidate windows and doors. SAM 2 produces masks for every candidate. SIFT correspondences and a RANSAC homography register one photograph to the other. The reconstruction retains masks over the central wall that match the same label in both views with IoU of at least 0.42. Duplicate boxes around frame and pane are merged by envelope overlap. Twelve distinct windows qualified. Median RANSAC inlier reprojection error was 1.09 pixels at 1,000-pixel image width, and the 90th percentile was 2.19 pixels. A mapped entrance center held out of the rectangle fit was 0.73 m from its projected station horizontally. These diagnostics measure image alignment and one horizontal point. The model has no independent per-window vertical or depth measurements. [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) · [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-tiny) · [OpenCV feature homography](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html)

Each observed contour produces two closed solids. A 1024×512 rectified crop covers 171.95 m² of unobstructed masonry and windows above and around the portico. The support polygon is explicitly annotated. Pixels outside it are removed before rectification. The closed wall panel and four fully supported window frames and panes use the licensed photograph. The other eight use a median pane color and an estimated frame swatch. Wall and pane colors include photographed lighting. The render relief of 0.125 m is estimated. Unregistered parts of the building retain the general exterior shell. The two simultaneous views can confirm repeatability within their capture session. They cannot confirm that these features survived into the LiDAR or aerial imagery acquisition years.

## Repeat the offline derivation

Use Python 3.12 in the project checkout with its optional vision dependencies (`pip install -e '.[vision]'`). Rebuilding a region with the checked-in observations only needs the standard generator dependencies. Run the following from the project root. The first command downloads the two originals, verifies their SHA-256 digests and reconstructs the observations from the saved pixel masks. The optional second and third commands rerun both pinned vision models on CPU and then repeat registration with those fresh masks.

```sh
facade=worldblox/data/facades/w24024509
cache=.cache/facades
python tools/register_facade.py "$facade-controls.json" "$facade-segments.json" "$cache/rederived.json" --cache "$cache" --preview "$cache/confirmed.png" --texture "$cache/rederived-wall.jpg"
python tools/segment_facade.py --output "$cache/segments.json" "$cache/east-b.jpg" "$cache/east-a.jpg"
python tools/register_facade.py "$facade-controls.json" "$cache/segments.json" "$cache/fresh.json" --cache "$cache"
```

The geometries use the normalized building identifier. Adding another observed facade requires corresponding controls, calibrated photographs, verified image rights and accepted observations. The region compiler suppresses registered openings on clipped footprints.
