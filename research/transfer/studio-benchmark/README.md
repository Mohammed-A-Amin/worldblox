# Studio benchmark for textured GLBs and native terrain

Both pipelines use the default public Worldblox inputs, the same generic facade kit, and six fixed cameras per region. The direct mesh control uses the GLB pipeline's complete source geometry without the GLB serialization step. The native arm substitutes voxel Terrain for the ground tiles and builds facade instances in Luau. It keeps the same authored path and prop meshes. Its triangle count covers MeshParts. Roblox's terrain renderer tessellates the voxels separately.

Run the benchmark from the project root. Use the recorded cache snapshots for a matched replay. Each `scene-recipe.json` records map response and elevation hashes, tile heights, the facade atlas, placement rules, camera poses, and the rubric. The capture script uses a dedicated local Studio place. It clears terrain in that capture place between treatments.

```sh
python research/transfer/studio-benchmark/setup.py build/studio-benchmark
python research/transfer/studio-benchmark/capture.py build/studio-benchmark/Berkeley
python research/transfer/studio-benchmark/capture.py build/studio-benchmark/Rotterdam
python research/transfer/studio-benchmark/report.py build/studio-benchmark
```

Use **Blind review.jpg** and **Review scores.csv** together. Score the facade relief and trim, material definition, silhouette, and pavement transitions where relevant on a 1–5 scale. A score of 1 means detail is absent or obscured, 3 means readable with visible artifacts, and 5 means crisp and coherent. Ties are valid. Leave unseen criteria blank and keep the review key hidden until scoring is complete.

The pavement check compares recipe coverage with the shared paving triangles visible above each ground surface at 13 probes on each of two paths per site. The facade check counts intended module centers projected into the camera frame. It does not measure occlusion. The seam check compares height change across 29 paired probes near the Rotterdam tile boundary. `calibrate.luau` measures local Terrain's voxel sampling on synthetic plates independently of either site.
