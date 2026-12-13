# Worldblox building-use decisions

These files document a follow-up to the Worldblox class demo. The evaluation asks whether a selector's broad building-use choice agrees with the use recorded by San Francisco Planning. The reference comes from a municipal parcel record. The results concern building-use decisions. Evaluating the resulting façades or the original demo would require different observations.

## Two cohorts

**Washington Square pilot.** Among 399 eligible cases in tile x16_z6, we took the first 32 in a deterministic hash ordering. Independent parcel records classified 31 as housing and one as service. The pilot contains no retail or employment reference. A constant housing prediction gives 31 agreements. We used the pilot to inspect the first question and develop the two subsequent variants. The Washington Square results are exploratory.

**Five-district holdout.** We sampled 16 different buildings from the Financial District, Mission near 24th, Outer Sunset, Dogpatch and Alamo Square. Four buildings were drawn from each of the four reference classes. These 16 buildings and their matched parcels are geographically separate from the pilot. All three question variants were fixed before obtaining any predictions from these 16 holdout inputs. The comparison gives each class equal weight. A single building changes its class result by 25 percentage points. The eligible pool was 1,221 housing, 109 employment, 70 retail and 16 service buildings. The 16-case result should not be interpreted as an estimate for all San Francisco buildings.

The frozen pipeline kept whole building footprints associated with a single substantial parcel match. It excluded ambiguous and mixed uses, invalid outlines and footprints crossing the tile boundary. A residential-unit record maps to housing, retail floor area to retail, professional or medical floor area to employment, and production, distribution or repair floor area to service. The full filters, hash-order selection and sources are in each cohort's manifest and preparation script. The reference is at parcel level and source dates differ.

## Inputs and responses

Each blinded-input JSON line contains an opaque case ID, map tags, centroid-relative footprint in meters, area, height, height source and the district used by the compiler. The footprint coordinates run east and south from the centroid. Names, addresses and absolute case coordinates are omitted. The city reference and fixed-rule output are in separate CSV files for scoring. The collector sent the remaining fields as a JSON object after removing the opaque ID. The reference use and fixed-rule decision were withheld from the model. The native project rule is run on the original map feature and its broad group compared with the archived compiler where available. All 32 pilot rows and 15 holdout rows have a matching archived decision. The remaining holdout row has a freshly computed rule output but no archived comparison row.

The three named question files contain the original, revised and placement TypeSafe choice requests (instructions and per-class criteria). The original question permits abstention when evidence is weak. The revision adds guidance about interpreting the footprint while retaining the option to abstain for ambiguous evidence. After observing the pilot, the placement question asks the model to choose a provisional exterior template even at low certainty. Its abstention criterion is limited to unusable geometry or a use outside the four choices. This deliberately changes the cost of guessing. The collector checked the questions against the live console editor before the accepted runs. The model selector was jev-latest. All outputs here identify the model as `jev-1.14.0`. Responses include the selected option, its separate confidence field, and the probabilities returned for all five options, including abstain. Each response preserves the probabilities as supplied. The service reports confidence separately from the probability of the winning option. Individual probabilities describe that model response, not observed long-run frequencies.

To compare one building across all three questions in a spreadsheet, open its cohort’s `case-results.csv`. The probability fields keep the precision returned by the service.

Each `*-responses.jsonl` is a verbatim copy of the saved case-and-response records for one method and cohort. The collector attaches the opaque case ID to the service response. The collector checked the submitted state by clipboard readback. The service does not echo a question digest. The question hashes pin the recorded question files, and the relation between each file and its run comes from the collection procedure. Collection checks caught two routing mistakes. An initial attempt repeated pilot inputs in the holdout collection, and another sent the original question in place of the provisional-mesh question. The repeated queries were excluded and the affected sets were recollected. The accepted sets were checked against their expected case IDs, response model and input-token signatures. Cross-cohort or incomplete collections cannot be scored by the supplied script.

## Results

### Washington Square pilot

| Method | Agree | Wrong use | Abstain |
| --- | ---: | ---: | ---: |
| Map-only fixed rule | 1 | 0 | 31 |
| Always housing | 31 | 1 | 0 |
| Jev, original | 1 | 0 | 31 |
| Jev, revised | 1 | 0 | 31 |
| Jev, provisional mesh | 29 | 2 | 1 |

### Five-district holdout

| Method | Agree | Wrong use | Abstain |
| --- | ---: | ---: | ---: |
| Map-only fixed rule | 0 | 0 | 16 |
| Always housing | 4 | 12 | 0 |
| Jev, original | 3 | 1 | 12 |
| Jev, revised | 8 | 2 | 6 |
| Jev, provisional mesh | 12 | 4 | 0 |

Agreement uses all selected buildings, including abstentions. No building changes cohorts between question variants.

## Reproduce the calculations

Run `python3 -B score.py` in this directory. It reads both frozen inputs, each cohort's references and six response logs. It verifies input hashes, question hashes, complete unique case sets, the model version, and each five-option distribution. It prints the contents of `summary.json`. No model call is required to reproduce the measured results. To verify file integrity, compare archive members with `SHA256SUMS`.

The score uses one independent municipal use per building. Correct, wrong and abstained counts sum to the cohort size. Overall agreement includes abstentions in its denominator. Coverage counts answered cases. Agreement among answered cases has a different denominator and is null if a method answered none. The fixed-rule comparison uses the project's original broad groups. The constant comparator always selects housing. Each method is evaluated on exactly the same buildings within a cohort. Paired differences count agreement gained and lost relative to the comparator. Class counts and paired comparisons against both the fixed rule and the always-housing comparator are included in `summary.json`. Do not pool the two cohorts.

## Sources and licenses

Map data © OpenStreetMap contributors, licensed under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and distributed through [Geofabrik](https://download.geofabrik.de/north-america/us/california/). The manifests identify the December 6, 2026 Northern California extract and source hashes. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright).

Parcel-use reference: City and County of San Francisco Planning Department, [San Francisco Land Use](https://data.sf.gov/d/c5ge-t6pj), August 17, 2026 inventory. The publisher's dataset metadata identifies [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Worldblox's team authored the procedural rule. The three response sets per cohort identify TypeSafe's Jev decision model. [TypeSafe Choice documentation](https://docs.typesafe.ai/primitives/choice).
