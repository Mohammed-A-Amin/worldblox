# Scheduling image crops for physical window reconstruction

A small regression model predicts which of four overlapping high-resolution crops adds the least useful information. Its inputs are a single full-frame detector pass and cheap grayscale gradients. The generator can spend its fourth pass on a different region of the same photograph without requesting a label. A separate 3D experiment tested whether this makes better windows in physical space. [Detector and original rule](protocol.md) · [Ridge model and frozen external split](three-crops.md) · [Calibrated evaluation](geometry-protocol.md)

| Corpus and method | Matched / annotated | False detections | Precision | Model passes |
| --- | ---: | ---: | ---: | ---: |
| eTRIMS, full photograph | 586 / 1,014 | 35 | 94.4% | 60 |
| eTRIMS, four extra crops | 754 / 1,014 | 71 | 91.4% | 300 |
| eTRIMS, learned three extra crops, held-out geographic filename prefixes | 740 / 1,014 | 67 | 91.7% | 240 |
| CMP, full photograph | 853 / 1,467 | 89 | 90.6% | 40 |
| CMP, four extra crops | 966 / 1,467 | 141 | 87.3% | 200 |
| CMP, learned three extra crops | 947 / 1,467 | 137 | 87.4% | 160 |

The original full-photo gate spent 268 passes for 744 eTRIMS matches, missing the preset 20% savings target. The learned policy used 160 passes on 40 unseen CMP images, against 200 for exhaustive crops. It retained 98.0% of the exhaustive matches and lost 1.30 percentage points of recall. Summed pass times were 380 and 469 seconds on the local CPU; these exclude loading and the scheduler's overhead. An actual live run on eight CMP photographs executed 32 forwards and reproduced every expected box exactly. The equal-budget hash and anchor-count controls found 934 and 933 windows. The paired 95% interval for recall gain over hash spans zero, and 27.8% of 10,000 random crop schedules achieved at least the learned recall. The evidence supports the simpler budget decision more strongly than the learned ranking. The eTRIMS authors report 1,016 windows in their table and we decode 1,014 positive instance IDs. The two-count difference is unresolved. [eTRIMS photos and license](https://www.ipb.uni-bonn.de/projects/etrims_db/index.html) · [CMP facades](https://cmp.felk.cvut.cz/~tylecr1/facade/) · [All initial trials](results.json) · [Development](priority-development.json) · [Transfer](priority-transfer.json) · [Uncertainty](priority-intervals.json) · [Live replay](live-check.json)

In the ETH3D courtyard, we passed six calibrated construction photos through the same three policies and reopened their exported meshes. All three matched the same 47 of 67 hand-marked observations in nine withheld viewpoints, with one in-scope unmatched proposal each. Whole-image, exhaustive and budgeted inference respectively used 6, 30 and 24 passes. Their apertures covered 789, 750 and 1,180 square pixels of independently marked solid wall. In the last oblique view the 90th-percentile distance to scanner-backed observed corners was 0.661, 0.691 and 0.710 m. The two crop policies emitted 18 apertures versus 16 with the full images. Their additional geometry brought zero extra matches in the marked areas. Keep the whole-photo route for these metric reconstructions. Retain the budgeted option for two-dimensional evidence discovery. These held-out views share a courtyard used during solver development and their observations repeat physical openings. [Official multiview benchmark](https://www.eth3d.net/datasets) · [Every exported mesh hash, physical and image grade](calibrated-results.json)

The pinned Grounding DINO model is used unchanged. Slicing draws on SAHI; predicting where more computation might help also draws on earlier adaptive detection work. The learned three-of-four scheduler and comparisons here are project experiments. [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) · [SAHI](https://github.com/obss/sahi) · [Adaptive Feeding](https://openaccess.thecvf.com/content_ICCV_2017/papers/Zhou_Adaptive_Feeding_Achieving_ICCV_2017_paper.pdf)

Run in the project root with the geometry and vision Python environments and the cached study data. The model, source detector revision and file hashes are checked in the inference and grading receipts. The calibrated study uses the same six source photographs and splits as the original opening experiment. The raw research images stay under their providers' respective terms.

```sh
export PYTHONPATH=. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
s=research/transfer/etrims-windows
o=build/etrims-windows
v=/tmp/worldblox-facade-vision/bin/python
g=/tmp/worldblox-env/bin/python
"$v" "$s/predict.py" --output "$o/predictions"
"$g" "$s/grade.py"
"$g" "$s/priority.py" fit
"$v" "$s/predict.py" --cmp-archive build/facade-selection/CMP_facade_DB_base.zip --output "$o/cmp-predictions"
"$g" "$s/priority.py" transfer
"$g" "$s/uncertainty.py"
"$v" "$s/run_selected.py" --replay build/facade-selection/CMP_facade_DB_base.zip --output "$o/live.json"
photos=build/eth3d-courtyard/courtyard/images/dslr_images_undistorted
"$v" "$s/run_selected.py" --images "$photos"/DSC_{0286,0290,0294,0302,0304,0305}.JPG --output "$o/courtyard-live.json"
eth=research/transfer/eth3d-openings
"$v" "$eth/detect_views.py" --stage construction --sliced --split "$eth/opposite-split.json" --output "$o/opposite-all.json"
"$g" "$s/geometry.py"
```
