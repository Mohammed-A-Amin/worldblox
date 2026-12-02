# Giving an agent a few cases that test a shared generator rule

The packet builder reads a completed Worldblox regional review and a developer-supplied allow-list of tiles. It selects an ordinary failure, the hardest failure, and an observed passing control for each kind of discrepancy. An agent can use those examples to investigate a repeatable change and replay the whole development area. Keep validation captures and regions in a separate evaluator. This command generates packets and does not run a model or modify meshes.

| Development selection | Measured findings reported by category | Shared-rule packets | Distinct example buildings or tiles |
| --- | ---: | ---: | ---: |
| Western Berkeley campus, rows 0–5 and columns 0–3 | 65 | 7 | 15 |
| Western two tiles of central Nairobi | 3 | 2 | 2 |
| Western two tiles of the Pacific sample | 0 | 0 | 0 |

A finding in this table means an OSM roof parent or an environment category in a tile. One tile can have separate water, stair and canopy findings. The counts measure the size of agent inputs. They do not measure agent hours saved or accuracy after repairs.

**Berkeley.** Ten of 71 eligible measured roof parents exceeded 2 m screened p90. They produced one acquisition-date and roof-geometry investigation. Its representative measured 4.49 m across 22 probes, its hardest case measured 19.35 m across 727, and its control measured 1.03 m across 671. The packet asks the agent to compare acquisition dates, vegetation and registration first. The contact and canopy groups separately cover seven tiles with buried stairs, one with a buried bridge, nine with buried water, 17 with missing tall-green proxy hits, and 20 with crowns outside that proxy. One tile had high independent terrain error. There was no passing missing-canopy control among the selected tiles with eligible positive observations. The report counted 26 sparse roof features and 32 parents clipped or crossing the permitted area. [Berkeley development packets](berkeley-west.json)

**Nairobi.** The fallback region has coarse elevation and no independent roof flight. The compiler grouped two internal geometry problems, ground-cover burial and ordinary road burial. Its three fully-contained building features had no independent roof reference. Neither passed or failed a roof accuracy check. [Nairobi development packets](nairobi.json)

**Pacific.** There were no mapped circulation findings or buildings in the selected tiles, and neither tile had independent terrain or canopy evidence. The result contains zero proposal packets and explicit evidence gaps. [Pacific development packets](pacific.json)

## Keeping building parts together

The campus has 400 source features and 361 mapped building parents. Sixty-two features belong to 23 multipart buildings. For example, the central and outer sections of Wheeler Hall have different source IDs but share one outline. Two parent groups cross an interior geographic split boundary into the buffer. No parent spans the western development and eastern assessment groups. The eight examples in the small training set come from eight different parents. On the conservative campus model the western selection returned seven investigations, using 16 example subjects. Nine of 65 measurable roof parents were flagged. The earlier table describes a different assembly and grouping version. [Source and split audit](physical-parents.json) · [Updated agent packets](physical-parent-queue.json)

## How cases are selected

- A roof case is a whole OSM parent. Multipart feature IDs sharing that parent are grouped before examining their grades. Every sibling owner must be on the allow-list and the box spanning all siblings' full exported east/south extents must fit inside the union of selected tiles. A missing extent or a parent clipped at the original regional boundary excludes the whole parent. This can exclude legitimate examples, particularly near irregular allow-list boundaries.
- A screened roof measurement needs at least 20 independent mesh hits. For a measured parent, the largest measured sibling p90 supplies its rank. A parent with some unmeasured siblings can supply a demonstrated failure but cannot supply a passing control. Sparse results, absent references and unsupported elevations are counted separately.
- Environment cases identify the affected tile and category. Road, bridge and stair material absence is separate from terrain burial. Water and ground cover also separate missing coverage from burial. Canopy positives and canopy outside the reference each have their own assessable denominator. Ground-height discrepancies use an illustrative 0.5 m p90 threshold with at least 20 independently assessed sites. Fractions of exported surfaces below terrain measure mesh consistency. Canopy comparisons use a proxy and cannot identify individual real trees.
- The worst failing value supplies the hard case. The failing example closest to the median supplies a different representative when possible. The passing control has the closest number of measurements to the hard case. Stable IDs break ties. A single failure fills both example roles; a missing eligible control is recorded as null. Agents should develop a rule that depends on the observed geometry or source quality. A separate evaluator must test its performance elsewhere.
- The output includes selected example IDs, development counts, evidence gaps and the assembly digest. Full-region totals, neighboring observations, original review paths and validation/deployment examples are excluded. The upstream regional review contains all areas and belongs on the evaluator's side of the boundary. Only the generated packet should be provided to proposers.

## Run a selection

From the repository root with the project Python environment enabled, use `--tile` once for every permitted development tile. The following Nairobi example reads the existing regional review and writes a standalone JSON packet.

```sh
python -m worldblox.review_groups build/nairobi-regional-review \
  --tile r00_c00 --tile r01_c00 --output build/nairobi-development-packets.json
```

The review directory must contain `summary.json`, `buildings.json`, `environment.json` and `work-queue.jsonl` from the same assembly. No network access, API keys or OSM cache are needed to group the observations. These Berkeley receipts use the fitted-ground campus with the placed South Hall, assembly `dc5778b3ce19…`, the most recent complete region review available for the experiment. The separately generated clearance-guarded campus has a different digest and must be graded as its own asset.

## Reproduce the three results

```sh
PYTHONPATH=. python research/review-groups/replay.py --output build/review-group-replay
diff research/review-groups/berkeley-west.json build/review-group-replay/berkeley-west.json
diff research/review-groups/nairobi.json build/review-group-replay/nairobi.json
diff research/review-groups/pacific.json build/review-group-replay/pacific.json
diff research/review-groups/verification.json build/review-group-replay/verification.json
python -m pytest -q tests/test_review_groups.py
```

The replay also removes outside-tile roof labels and environment results, removes regional aggregate statistics, reverses the feature and work-queue ordering, and repeats a tile selection. The generated packet must remain identical. The focused tests cover crossing parent geometry, siblings on unauthorized tiles, sparse evidence, absent references, null controls and build identity mismatches. [Isolation checks and output digests](verification.json)

The [per-way edit lower-bound experiment](way-cost.md) separately compares the full Berkeley and Oakland original and final meshes. It measures distinct map features with recovered samples under a one-way-at-a-time repair assumption. Its full-region results are isolated from the development packet generator.
