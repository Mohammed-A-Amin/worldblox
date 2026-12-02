# Hilgard Hall automatic multi-view trial

We selected one 2012 construction session from the regional Wikimedia inventory by metadata. The frozen split contains 20 original photographs by Almonroth, with individual credit, CC BY-SA 3.0 license, URLs and pinned file digests. We reserved Sanfranman59's 2009 photograph before downloading the construction inputs. The reserved file was absent from the reconstruction directory. [Source split and credits](capture-split.json)

COLMAP 4.2.1 on CPU extracted features from all 20 original images and exhaustively tested all 190 image pairs. Fifty pairs had at least 15 geometrically verified correspondences. Incremental mapping recovered one component with four cameras and 134 sparse points. Mean track length was 3.21 views. Mean reprojection error was 0.46 pixels in the fitted cameras. None of the 20 photographs provided an EXIF GPS camera position. There was no measured alignment of this component to the campus, dense wall coverage, or independent facade grade. Hilgard therefore keeps its existing campus shell. [Result](results.json) · [COLMAP](https://colmap.github.io/tutorial.html)

The trial illustrates why collecting many images under a building's name cannot establish a complete metric model. The selector can run before a human opens any photos. The stage after sparse matching is to register useful tracks to real control points and fit visible wall details. Suitable controls include surveyed 3D corners or equivalent metric observations with known correspondences. Reprojection in construction views alone cannot verify scale.

```sh
python -m pip install -e '.[photogrammetry]'
python -m tools.reconstruct_views research/berkeley/hilgard/capture-split.json --output build/my-hilgard
```

The first invocation retrieves originals into the local cache and respects rate-limit responses. Replays reuse hash-checked images. The sparse component, COLMAP camera model and reconstruction database are local analysis outputs.
