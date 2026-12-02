# F30 · Should the system ask for one example?

A source-only rule declined to spend an opening annotation on the held-back north and west elevations of the Samuel G. Wiener House. It evaluated six prospective repeat families. Only one had two distinct corroborating detections, and eight additional look-alikes lacked corroboration. No family met the frozen conditions. The unchanged detector produced 14 candidate boxes. [Prospective conditions](PROTOCOL.md) · [All eligible families and the abstention](frozen-request.json)

| Strategy | Local traces | Matches at IoU ≥0.50 | False positives | Misses | Matched width MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Detector | 0 | 6/7 | 8 | 1 | 0.035 m |
| Corroboration before requesting one example | 0 | 6/7 | 8 | 1 | 0.035 m |
| All traced reference boxes | 7 | 7/7 | 0 | 0 | 0 by definition |

Both automatic arms also match the same six at IoU ≥0.75. North supplied four of five clear window assemblies, missing the first-floor fernery. West supplied both the tall fixed stair glazing and the narrower entrance door. Source notes distinguish the entrance from the open carport and a former screened porch. The width error describes the six correct correspondences and excludes the eight false proposals and the miss. Two coarse elevation regions and two scale-bar endpoints were provided in every arm. [Source outlines and six ambiguous or excluded cases](oracle.json) · [Per-view results and metric widths](results.json)

The two panels were held out from F29; this remains the same Louisiana house and drafting style. The method added zero false apertures and zero correct apertures. It authorized no new geometry, and the eight false raw detections illustrate why those proposals cannot be exported as verified geometry. The experiment measures a decision to abstain, with no observed positive gate example on this sheet. [Source, rights and credit](https://www.loc.gov/resource/hhh.la0503.sheet/?sp=11)
