# Reusing surveyed or designed exterior detail from IFC

When a project publishes a detailed IFC building model, WorldBlox can extract the actual geometries of the modeled windows, doors, wall layers and railings with a single source adapter. Every component carries a stable identifier and a ledger of its exact exported triangles. This is a standalone import into a local metre frame. Site registration against GIS and a survey of finished construction are separate checks. A site-level address or an IFC `RefLatitude` alone cannot validate alignment. [buildingSMART IFC](https://technical.buildingsmart.org/standards/ifc/) · [IfcOpenShell tessellation, placements and materials](https://docs.ifcopenshell.org/ifcopenshell-python/geometry_processing.html) · [geometry settings and units](https://docs.ifcopenshell.org/ifcopenshell/geometry_settings.html)

## What the generator does

1. Read standard `IsExternal` properties on supported IFC envelope classes, including inheritance from a type. Preserve component-level evidence. Where an exterior aggregate has no body, check its direct `IfcBuildingElementPart` children and omit any explicitly flagged as internal. Preserve the source's wall voids. [buildingSMART external-element definition](https://buildingsmart.or.kr/newsfile/ifc4_3/HTML/property/IsExternal.htm)
2. Cross-check openings against their wall hosts. An opening with a missing or contradictory exterior flag can qualify if it explicitly fills an opening in one exterior wall and at least one boundary is physical and every available `IfcRelSpaceBoundary` label for the component says `EXTERNAL`. A supplemental model must agree on the component's GlobalId, IFC type, placement axes within `1e-6` and position within 1 mm in the models’ local frames. Reject conflicting boundary labels or moved components for this inference. Flag a conflict if an explicitly exterior opening has exclusively internal boundaries. It remains in the explicit layer for review. The provider's IFC2SB process computes boundaries from building topology. It provides a second source of **design evidence**. [IFC2SB algorithm paper](https://doi.org/10.26868/25222708.2021.30156) · [authors' implementation](https://github.com/RWTH-E3D/IFC2SB)
3. Tessellate the selected bodies, apply the complete IFC placement chains, retain original surface normals and transform project XYZ in metres into local glTF +X, +Z, −Y. Batch by class, diffuse color and opacity under the project's 20,000-triangle cap. Publish attribution and the reversible coordinate origin in each GLB. Materials use design style colors, approximate roughness and a neutral fallback for unassigned styles. A JSON receipt keeps the face ranges and the source of every promoted opening. The runtime dependency is optional. [Adapter](../../../worldblox/ifc_exterior.py)

## Field case and cross-authoring transfer

| Check | Schependomlaan design, Nijmegen | DigitalHub architectural model, separate RWTH publisher |
| --- | ---: | ---: |
| Authoring path / IFC length unit | Archicad IFC2X3 / millimetres | Revit IFC4 / metres |
| Exterior components from flag and assembly logic | 1,378 | 112 |
| Windows / doors from that pass | 259 / 85 | 0 / 8 |
| Windows / doors after host and space-boundary corroboration | 259 / 85 | 47 / 8 |
| Buildings or openings individually edited | 0 | 0 |

**Nijmegen.** The final export contains 87,034 triangles in 48 batches. Its envelope spans 23.436 × 23.515 m horizontally and 14.780 m vertically, including foundation elements. Following explicit IFC decomposition recovered 20 child components belonging to four walls. Another 50 wall bodies each have one fully subtractive opening and correctly emit zero triangles. The 344 exterior window and door components include compound assemblies. Only 40 distinct filled wall openings have explicit exterior-window links and 19 have explicit exterior-door links. The dataset owner identifies the IFC as an engineering design produced by ROOT bv from design CAD. Construction-stage surveys are archived separately. [Project and roles](https://github.com/openBIMstandards/Archive-DataSetSchependomlaan/blob/e6971d897b60f04ea28b4e3f2acf80d05f269197/README-old.md) · [design IFC](https://github.com/openBIMstandards/Archive-DataSetSchependomlaan/blob/e6971d897b60f04ea28b4e3f2acf80d05f269197/Design%20model%20IFC/IFC%20Schependomlaan.ifc) · [CC BY 4.0 license](https://github.com/openBIMstandards/Archive-DataSetSchependomlaan/blob/e6971d897b60f04ea28b4e3f2acf80d05f269197/LICENSE.MD)

**DigitalHub.** The architecture file explicitly marks all 47 windows as interior even though every one fills an opening in an explicitly exterior wall. It also assigns 13 explicitly interior doors to exterior walls. Loading a second, separately processed version of the design with 4,142 space-boundary relations recovered geometry for all 47 windows and added zero doors. The 13 doors have exclusively `INTERNAL` boundaries. Six of the eight explicitly exterior doors also have exclusively internal boundaries and remain flagged for review. The same source still has three exterior assemblies without directly exported bodies. This is a measured transfer between authoring tools and two IFC versions. The boundary model participated in selection, so an independent image or scan would be needed to verify which openings exist on the finished building. [RWTH dataset and processing methods](https://github.com/RWTH-E3D/DigitalHub) · [architecture](https://github.com/RWTH-E3D/DigitalHub/blob/36565d529b4dadeca625de2b793d7e16700171e9/Version_2/DigitalHub_FM-ARC_v2.ifc) · [boundary model](https://github.com/RWTH-E3D/DigitalHub/blob/36565d529b4dadeca625de2b793d7e16700171e9/Version_1/FM_ARC_DigitalHub_with_SB_v1.ifc) · [MIT license](https://github.com/RWTH-E3D/DigitalHub/blob/36565d529b4dadeca625de2b793d7e16700171e9/LICENSE)

## Measuring reality separately

For Nijmegen we also checked RAAMAC's week-30 drone-derived construction cloud, with 1,503,436 points. We sampled 10,000 points per class proportional to modeled surface area, measured nearest scan-point distances, and repeated the query at four horizontal displacements of ±2 m. The LAS header has no CRS or unit. The experiment assumes the published coordinates use the design's millimetre frame and applies no fitted transform. The host and opening tests above never see these points. [Archived construction scan](https://github.com/openBIMstandards/Archive-DataSetSchependomlaan/blob/e6971d897b60f04ea28b4e3f2acf80d05f269197/Point%20Clouds/Week%2030/LAS/De%20Schepen%20week%2030_t.las) · [Bosché on scan support and CAD registration](https://www.research.ed.ac.uk/en/publications/automated-recognition-of-3d-cad-model-objects-in-laser-scans-and-/)

| Design surface | Samples within 20 cm of a scan point | Best of four displaced controls |
| --- | ---: | ---: |
| Window components | 34.81% | 27.67% |
| Door components | 39.92% | 34.27% |
| Wall components | 24.74% | 22.78% |
| Railing components | 39.64% | 43.72% |

The window, door and wall groups favor the original placement. One can be close to a glass opening because the scan saw adjacent masonry or scaffolding. The railing result illustrates why proximity alone cannot identify an object. Surface samples include faces that an exterior camera cannot see. Partial construction, occlusion, registration error and design differences can each lower coverage. These measurements establish neither individual opening truth nor present-day dimensions. [Scan diagnostic](scan_check.py) · [Complete results](results.json)

## Replay

From the project root, activate the project's Python 3.12 environment and run:

```sh
python -m pip install 'ifcopenshell==0.9.0.post1'
sh research/transfer/ifc-exterior/replay.sh
python -m pytest -q tests/test_ifc_exterior.py
```

The replay uses pinned source URLs for both projects, caches their models under `build/`, verifies every serialized face range is owned exactly once, and reapplies source-local placements independently against GLB vertex and triangle-centre point sets. The full GUID ledgers are beside each `exterior.glb`. Source-preservation errors are reported in metres. The checked-in results include source and GLB hashes for all three exports. No API keys are necessary. Run `node research/transfer/ifc-exterior/validate.cjs /absolute/path/to/gltf-validator` from the project root to repeat the optional Khronos validation. [Reproduction script](replay.sh) · [Face and placement verification](verify.py) · [Khronos validator](https://github.com/KhronosGroup/glTF-Validator)

The class names, evidence thresholds and exporter contain no site names or hand-entered window locations. Regional use still depends on access to design geometry with rights to use it and independent evidence for the building's location and construction date. The Berkeley release has no matching campus-wide IFC source attached. Its building-façade coverage is unchanged by these transfer experiments.
