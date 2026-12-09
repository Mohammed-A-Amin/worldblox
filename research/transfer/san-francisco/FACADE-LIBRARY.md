# San Francisco facade library

The [city profile](../../../worldblox/data/cities/san-francisco.json) selects existing Worldblox window, storefront, entry and trim families using map tags and broad architectural patterns. The [North Beach profile](../../../worldblox/data/cities/san-francisco-north-beach.json) keeps the original smaller rectangle and four street/roof view areas for a detailed repeatable study. Both use version `sf-facades-1`. The profiles contain inferred style choices. Measured footprints and heights have independent sources.

## What the photographs establish

Eleven development photographs cover North Beach, Alamo Square, the Mission, the Sunset, Dogpatch, and the Financial District. Each thumbnail on this [development contact sheet](facades-development.jpg) gives its creator, license and Commons page ID. The [manifest](facade-photos.json) has the full credit, source and license URLs, capture dates, crop and hashed download. Each photo retains its original license. The sheets use resized full frames and add captions. The build uses procedural materials and geometry. It does not need to redistribute photographs as game textures.

| Subject | Visible evidence | Family used and where it falls short |
| --- | --- | --- |
| North Beach stores | Molinari has wide display glass under an upper pair of bays. Z. Cioccolato has a display window next to a recessed entrance. An independent oblique view shows how the display line meets the sidewalk. | `street_retail` for retail. An awning, business sign or the position of a particular shop door requires additional evidence. |
| Powell, Mission and Alamo Square housing | Bays project beyond the main wall and stack across floors. The Mission photo shows a simpler side. Adjacent properties vary in trim. | More `residential_bays` when use is residential. `wood_residential` gives a simpler alternative. The projected window mesh cannot reproduce every compound profile or gable. |
| Sunset housing | A mundane row shows attached low forms, garages at sidewalk grade and varied upper openings. The city’s Sunset survey documents neighborhoods of similarly massed single-family houses. | Mix `restrained` and `residential_bays`. Garage-door locations remain unresolved. [Sunset context statement](https://default.sfplanning.org/Preservation/sunset_survey/Adopted_SunsetHCS.pdf) |
| Downtown offices | One Sansome has a regular grid. The Merchants Exchange shows a historic masonry front and a colonnade at its base. | Mapped employment in the Financial District core can use `modern_grid` or `classical_masonry`. The weighted pool does not establish which building has that style. [Downtown plan](https://generalplan.sfplanning.org/Downtown.htm) |
| Dogpatch industrial halls | Pier 70 has brick arches and a gabled end. The American Industrial Center has broad openings between pale piers. | `service` provides a basic industrial opening pattern. Long-span arches, exact piers and individual industrial roof profiles remain a coverage gap. |

The city’s [neighborhood commercial survey](https://sfplanning.org/project/neighborhood-commercial-buildings-historic-context-statement) and [citywide cultural resources survey](https://sfplanning.org/project/sf-survey-citywide-cultural-resources-survey) provide context across districts. One row of houses or a few photographed shops cannot establish how often a family occurs in a neighborhood. The weights are design priors. The district rectangles are small test zones around known types rather than legal neighborhood boundaries. Most of the city receives shared fallback rules. The profile rectangle includes offshore territory; the citywide geometry compiler must apply its own land boundary.

## How to apply the rules

1. In the detailed compiler, `city_profile.py` preserves the baseline classification when a building has a material or construction date tag. Otherwise it chooses the mapped use group, finds the first containing district, and selects a compatible family using the stable building seed. An unlisted use group keeps the shared classifier. Indoor use, tenant identity and unrecorded openings do not follow from an untagged footprint.
2. The JSON lists actual material keys per family. For example, `residential_bays` draws from stucco and painted siding; `classical_masonry` uses stone and cut stone. The color/material source is [architectural_facade.py](../../../worldblox/architectural_facade.py) and the texture scale is in [architectural_materials.py](../../../worldblox/architectural_materials.py). A building's mapped material has priority. These are role palettes, not photometric measurements from the photos.
3. The detailed compiler uses [campus_catalog.py](../../berkeley/accuracy-pilot/campus_catalog.py) for the window kit, trim, default bay spacing and floor spacing. Fronts of `residential_bays` start at a 3.5 m pitch and 3.1 m floor interval. The corresponding values for `street_retail` are 3.1 m and 3.15 m; `modern_grid` uses 3.2 m and 3.4 m. Width, height and depth vary with shared deterministic layout factors. We retained the existing dimensions because none of these images is registered and metrically calibrated.
4. [facades.py](../../berkeley/accuracy-pilot/facades.py) chooses frontage from mapped entry/path evidence, fits whole bays to a wall, uses quieter windows on residential sides and rears, and skips common walls. Ground-floor frontages get storefront and entry geometry where the fitter supports it. A citywide overview renderer can consume the same family and palette tables at lower detail; these fitting steps only describe the full detailed compiler.

## Recovering building use when OSM only says building=yes

Many ordinary San Francisco buildings have mapped outlines with no building type. In eight 256 m tiles, 655 of 700 building or building-part assignments initially received the generic restrained facade. SF Planning's August 17, 2026 land-use snapshot supplies residential-unit counts and retail, office, industrial or other use on individual parcels. These are existing-use observations, more informative than what zoning would allow on a site. [San Francisco Land Use](https://data.sf.gov/d/c5ge-t6pj)

The [adapter](city_parcel_use.py) enriches a generic map feature only when at least 72% of its area falls inside one usable parcel, no other usable parcel covers over 20%, and the parcel is at most five times its area. Explicit OSM use, material, date, retail, cultural and specialty tags take precedence. A single residential unit can support a house assignment. A parcel with residences and substantial retail evidence can support a mixed-use frontage. A skew toward a family is still an inference about appearance. We exclude parcels marked as garages, parking lots or open space. Ambiguous commercial mixtures and purely institutional classifications stay unresolved.

The source had 153,765 parcel rows. Of 150,292 eligible OSM features, 118,345 received a parcel use. The same eight tiles then selected the restrained family for 298 of 700 assignments. Near Mission and 24th, the count fell from 144/145 to 66/145, with 46 projecting-bay assignments and 28 retail assignments. In the Financial District test tile it fell from 64/68 to 25/68. This measures facade-family coverage; it does not test whether inferred windows occupy their real pixel locations. [Source hashes and filter counts](parcel-use-receipt.json) · [Initial sample](facade-probes.json) · [Parcel-assisted sample](facade-parcel-probes.json) · [Integrated compiler replay](facade-integrated-probes.json)

From the repository root, prepare the optional SF adapter after producing the city OSM index. It writes the parcel pages and an indexed assignment database under the same cache.

```sh
PYTHONPATH=. python research/transfer/san-francisco/city_parcel_use.py --cache .cache/san-francisco
```

## Checks another teammate can repeat

Use the separate [held-out Green Street and Richmond photos](facades-holdout.jpg) for auditing. The development set excludes both primary subjects and their capture sequences. The Green Street photo includes Gino and Carlo. Its named OSM POI lies in building way 32840024. Check the mix of upper bays and street-level openings, exposed corner, and uphill street. Use the Lake Street house to test an unusual brick residence outside the tuned districts. The [church photo](facades-landmark-audit.jpg) is a separate silhouette test for way 29902626. Test the two towers and their relative position to the nave against mapped or surveyed geometry before making a landmark fidelity claim. Historic photos may predate changes.

From the repository root, replay the photo downloads using Python with Pillow. Each download must match its recorded SHA-256 before the sheet is rendered.

```sh
python research/transfer/san-francisco/facade_contacts.py build/sf-photo-evidence build/sf-contact-sheets
```

The manifest records two further named retail sites matched by a point-in-building join. Molinari is way 206629810 and Z. Cioccolato is way 32611759. The other subjects have human-readable identifiers. No nearest-footprint attribution was guessed. Exact wall-opening accuracy has zero registered observations in this library and requires independent cameras and a ground truth annotation.
