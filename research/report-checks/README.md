# Reproducing the report measurements

Run these commands from the repository root. The [published data](../../report/site/assets) and the [editable Jev evaluation](../transfer/san-francisco/jev-evaluation) are in the repository. The original full-resolution photos, dataset ZIP and native Roblox exports are separate inputs.

## Building-use scores

```sh
python3 -B research/transfer/san-francisco/jev-evaluation/score.py
```

The scorer reads the saved questions, blinded inputs, reference labels and responses for all 48 buildings. It prints the same JSON as the published summary. It runs offline with Python 3.

## South Hall photo registration

```sh
python research/report-checks/replay_south_hall.py path/to/original-photos output/south-hall
```

Supply the two JPEGs named `east-a.jpg` and `east-b.jpg`. The [control record](../../worldblox/data/facades/w24024509-controls.json) identifies their sources and hashes. The script uses OpenCV, NumPy and Pillow. It verifies each input, repeats SIFT matching and RANSAC, and writes the feature-pair figure and registration JSON. The original report used OpenCV 5.0.0. With 5.1.0 the replay returned the same 186 matches, 43 inliers and errors to three decimal places. The OpenCV version and unrounded coordinates in the JSON can differ.

## Window detection

```sh
python3 research/report-checks/verify_cmp.py path/to/CMP_facade_DB_base.zip
```

The verifier uses the saved detector outputs and recomputes the matches against the dataset's XML window labels. It checks both score cutoffs on all 11 images and reports matched, proposed and labeled window counts. The [evaluation record](../transfer/facade-selection/cmp-evaluation.json) includes the source archive hash.

## Native façade replay

```sh
python3 research/report-checks/compare_native_facades.py \
  path/to/fixed-export path/to/jev-export path/to/original/place.rbxlx.zst output.json
```

Each export directory needs its original `Generation evidence.json` and one matching `.rbxlx` file under `Roblox Studio/`. Use the Washington Square exports for district `x16_z6` and install the `zstd` command. The check reads the façade batches from each place, compares the fixed export with the archived district and lists changed module counts by building. The report's [native replay JSON](../../report/site/assets/jev-native-replay.json) contains the recorded result.
