# F26 · Automatically proposing architectural doorways from a drawing

Develop on Greek Theatre sheet 312 at 1,300 px normalized width and use the source aperture controls from F25. Freeze method and all constants before scoring the 1903 sheet 308 and the HABS east elevation of John Muir House. Supply one panel rectangle per image with its base on the chosen architectural floor and top at the upper boundary for that façade/story. These are two manually placed corners per panel; the algorithm may use neither building identity nor manually drawn aperture bounds. Regions containing only partial architecture and roles such as cellar windows must be accounted for. Evaluate one-to-one bounding-box IoU ≥0.5. A missing target costs one insertion, and each false positive costs one deletion. Matching boxes can still require precision adjustment. An exposed historic acquisition and two different drawings cannot establish worldwide accuracy.

Frozen detector source SHA-256 before cross-drawing scoring: `fac83f3468c10ec35635b66464ac79ac5dc9b2c1df7a3af76e284d59bc1b543d`.

## What transferred

We used two independently drawn Greek Theatre stage sheets and two measured elevations of the John Muir House in Martinez, California. The HABS east elevation has two different entrance levels so it needs two wall/floor panels. The north sheet returned during catalogue discovery was retained as an additional test, with its own three entrances. Four sheets therefore supply five input panels and eleven drawing targets, including repeated observations of the three Greek Theatre apertures. The Muir east and north elevations are printed HABS CA-1890 sheets 5 and 4. The Web viewer includes a cover, making their image positions 6 and 5. [Greek drawings](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum5-greek-theatre-final-with-appendices-locked.pdf#page=308) · [East HABS elevation](https://www.loc.gov/resource/hhh.ca0124.sheet/?sp=6) · [North HABS elevation](https://www.loc.gov/resource/hhh.ca0124.sheet/?sp=5) · [HABS collection rights](https://www.loc.gov/rr/print/res/114_habs.html)

| Frozen method | Greek 312 development, 3 doors | Greek 308 full elevation, 3 doors | Muir east and north, 5 doors |
| --- | --- | --- | --- |
| Drawing ink and jamb grouping, F26 | 3 matched, 0 extra | 2 matched, 1 extra | 0 matched, 3 extra |
| Grounding DINO on whole sheets, then filter to specified floors, F27 | 1 matched, 0 extra | 1 matched, 0 extra | 2 matched, 0 extra |
| Same Grounding DINO on individual wall bands, F27 | 1 matched, 2 extra | 1 matched, 0 extra | 3 matched, 0 extra |
| Wall-band detector plus one manually traced family exemplar, F28 | 2 of 2 remaining matched, 2 extra | 1 matched, 0 extra | 4 of 4 remaining matched, 0 extra |

Matches use one-to-one box IoU ≥0.50 on the same panel. A geometrically nearby inaccurate box is an unmatched proposal and a missed target under this metric. On Greek 308 the raster method located all three horizontally, but the left box extended too far upward (IoU 0.497). That example needs one box resize if an editor can adjust it directly. Under IoU ≥0.75, F26 had 0/3, 2/3 and 0/5 matches across the three table columns. The one-exemplar F28 method at Muir passed 3/4 remaining boxes at 0.75. No Muir 3D asset or real-photo grade is implied by matching an archival drawing. [Frozen F26 case inputs and evaluation boxes](layout-controls.json) · [Raster results](layout-results.json) · [F27 full network outputs](layout-vision-results.json) · [F28 instance results](layout-exemplar-results.json)

**F26.** Resize the wall story to 320 px high, remove long horizontal ink strokes, find compact groups of vertical/dense strokes close to the supplied floor, then infer a clear aperture's extent from its vertical ink band. All thresholds were developed on the Greek Theatre source sheet and frozen before the two Muir sheets were scored. They fail on the clean HABS linework. [Detector](drawing_openings.py)

**F27.** Reuse `IDEA-Research/grounding-dino-tiny`, revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`, the same window/door prompt and box/text cutoffs 0.24/0.20 used by the campus photograph detector. Use unequivocal door labels, reject boxes away from the panel floor and suppress duplicates above 0.5 IoU. This experiment was registered after F26 had exposed the labels. No model parameters or selected floor bands changed. The nine CPU forward passes (four full sheets and five wall bands) took 33.1 seconds after loading, with two CPU threads. Count shows forward passes rather than people or agents. [Pinned model](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) · [Inference](vision_layout.py)

**F28.** Allow exactly one rectangular example supplied locally per building: the left side portal on Greek 312 and the left entrance on the Muir north elevation. Run normalized template correlation at three fixed relative scales with optional horizontal reflection. The trace itself is excluded from the evaluation on its source sheet. At Muir one opposite-side door matched the example with no false additions. The other north door and the two east openings came from the network. The template found no additional targets on a different sheet at either building. This retrospective test uses one frozen 0.60 correlation cutoff and the same images exposed by F26/F27. [Template matching and fusion](exemplar_layout.py)

## From ink to a true mesh

Using the three F26 proposals from Greek 312, we regenerated the stage wall with physical cutouts while holding the measured scale, placement and column geometry from F25 fixed. All three center rays pass through air; six adjacent rays hit the model. Khronos validated each standalone GLB with zero errors and warnings. On the already known but independently acquired 2009 photograph, automated opening IoU was **0.608, 0.701, 0.597**, vs **0.771, 0.912, 0.807** using the F25 hand trace and identical camera controls. The automated geometry overestimates opening widths by 0.324, 0.656 and 0.241 m. Consequently 0.5 overlap is sufficient to recognize these openings but insufficient for a claim of architectural precision. Rebuilding F25 after adding the optional aperture input reproduced both original GLBs byte-for-byte. A second full model run reproduced every raw proposal on the four whole sheets and five panels. The automatic variant remains a separate mesh. [Hash and verification receipts](layout-verification.json) [Actual geometry and photo measurements](layout-vision-results.json) · [Mesh compiler and checks](compare_layout.py)

## What labor is left

At Muir the neural pass alone left two missing north doors to draw, with zero false proposals. One reviewed exemplar let the template supply the second, taking the local drawing inputs to **three wall/floor bands and one traced entrance for five outputs**. Physical scale calibration, assignment from the drawing to a geographic wall, and final verification remain separate tasks. F26 on Greek 312 could propose all three openings from one band, but all three were less accurate in the independent image than the manual trace. No timed human study or per-building agent cost was measured. A geographically separate building, new archive and untouched acquisition are needed before selecting a universal method. These results support running both proposal types cheaply and requesting a reviewer for a representative repeated feature when the source style makes it beneficial. A measured plan, room storey, or observed geographic wall reference is still needed to place openings in a real-world scene.

## Replay

The two small HABS TIFFs are source drawings for this trial. Keep the UC report and derived raster in the ignored cache/build paths. Commands assume Poppler, the Worldblox geometry environment with OpenCV, and a separate Transformers environment with the pinned model downloaded. Collection rights and credits are linked above; no source drawing or photo is embedded in the experimental GLBs.

```sh
mkdir -p .cache/measured-elevations build/measured-elevations/layout
curl -fLsS 'https://cdn.loc.gov/master/pnp/habshaer/ca/ca0100/ca0124/sheet/00004a.tif' -o .cache/measured-elevations/muir-north.tif
curl -fLsS 'https://cdn.loc.gov/master/pnp/habshaer/ca/ca0100/ca0124/sheet/00005a.tif' -o .cache/measured-elevations/muir-east.tif
curl -fLsS 'https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum5-greek-theatre-final-with-appendices-locked.pdf' -o .cache/measured-elevations/greek-uc.pdf
pdfimages -png -f 312 -l 312 .cache/measured-elevations/greek-uc.pdf build/measured-elevations/native
pdftoppm -scale-to 2500 -f 308 -l 308 -png .cache/measured-elevations/greek-uc.pdf build/measured-elevations/detail
export PYTHONPATH=.
python research/berkeley/measured-elevations/score_layout.py
# Run this one command with the local Transformers/PyTorch environment.
HF_HUB_OFFLINE=1 python research/berkeley/measured-elevations/vision_layout.py build/measured-elevations/layout/vision.json
python research/berkeley/measured-elevations/compare_layout.py build/measured-elevations/layout/vision.json build/measured-elevations/layout/auto-glb
python research/berkeley/measured-elevations/exemplar_layout.py
node research/berkeley/measured-elevations/validate.cjs build/measured-elevations/layout/auto-glb
```
