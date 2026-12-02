# Can a shared rule fill gaps in a facade?

We used source models containing explicit window geometry as an answer key and hid some of their windows. The question was how many opening centers a regional generator could recover purely from repetition, without hand-fitting a building. This isolated the inference step. Camera calibration and window detection would contribute additional errors in a photo-based application. [Müller et al., image-based procedural modeling of facades](https://www.research-collection.ethz.ch/entities/publication/fb0d651b-322a-4675-89d8-d028fcbd43ad) · [Protocol recorded before each round](protocol.md)

We evaluated both published LoD3-containing building files in each of Chiyoda and Osaka from the PLATEAU catalogue. The raw files include 5,922 building records; 36 have LoD3 content, 26 contain explicit windows, and these have 1,069 window components in total. One building can contain many windows. A component center measures neither glass depth nor a reliably distinct opening in the completed physical building. The result describes these four source files. [Chiyoda city catalogue](https://api.plateauview.mlit.go.jp/datacatalog/citygml/13101) · [Osaka city catalogue](https://api.plateauview.mlit.go.jp/datacatalog/citygml/27100) · [Published API](https://github.com/Project-PLATEAU/skills/blob/main/skills/plateau-api/references/citygml-apis.md)

**First round.** We hid each component with probability 0.30 using its ID hash, then inferred missing internal columns from visible window spacing. On the development file the simple rule placed 56 correct centers out of 93 guesses. Requiring another row to show the same column kept 55 correct centers out of 61 guesses. On the second Tokyo file neither rule recovered a hidden center. The extra constraint improved precision on the development file and left most unseen windows unresolved. [First-round counts](results.json)

**Second round.** We grouped visible panels by plane even when source wall identifiers differed. Two matching columns on two rows could support transferring the position of a third window between those rows. We projected each file into its local metric UTM zone, then measured unique predicted and hidden windows within 0.45 m in the same building. Each figure below gives matched predictions out of all guesses. The second round treats both Tokyo files as exposed and uses Osaka as a new test.

| Mask and region | Hidden | Same-row spacing | Row translation |
| --- | ---: | ---: | ---: |
| Random components, Tokyo development | 270 | 56 / 93 | 87 / 106 |
| Random components, second Tokyo file | 32 | 0 / 2 | 4 / 5 |
| Random components, both Osaka files | 17 | 3 / 3 | 1 / 2 |
| Contiguous strip, both Tokyo files | 254 | 0 / 0 | 0 / 0 |
| Contiguous strip, both Osaka files | 9 | 5 / 5 | 0 / 0 |

For the strip test the scorer also supplies a spatial visibility mask, suppressing attempts to add windows in observed areas. The receipt includes raw proposal counts before applying that mask. Source-axis selection changed between rounds, slightly rotating the simulated strip in Tokyo. The ID mask is identical. Repeated patterns in source-modeled buildings can yield near-identical centers, so transferring these values to field accuracy would overstate performance. [Full per-building outcomes and input hashes](transfer.json)

**Generator decision.** Keep repeated-window hypotheses available for inspection when visible features support them. Exact placements require independent evidence. Prediction failures on the Osaka transfer and the fully hidden Tokyo strips rule out automatically filling every wall from one visible elevation. Prefer explicit regional survey openings by source ID where they exist. Escalate an unresolved *wall* when another observation can resolve many windows together. A location with unavailable evidence can be revisited when a new observation arrives. No production facade geometry was altered in this experiment.

## Replay

Select the `files.bldg` entries with nonzero `lod3` in the linked catalogues. Download their `url` fields to `build/tokyo-opening-audit/<code>.gml` for codes 53394509, 53394600, 52350441, and 52350420. Verify each file's SHA-256 against the receipts. The source model geometry remains in the ignored build directory. In the project Python environment run:

```sh
export PYTHONPATH=.
f=build/tokyo-opening-audit
python research/transfer/tokyo-openings/evaluate.py "$f/53394509.gml" "$f/53394600.gml" "$f/first.json"
python research/transfer/tokyo-openings/transfer_rows.py "$f" "$f/second.json"
cmp "$f/first.json" research/transfer/tokyo-openings/results.json
cmp "$f/second.json" research/transfer/tokyo-openings/transfer.json
```
