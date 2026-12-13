"""Assemble photo traces and checked host evidence for the Morgan Hall handoff."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CAMPUS = HERE.parents[1]


def load(path):
    return json.loads(path.read_text())


def source(folder, file, url, credit, digest, traces):
    path = CAMPUS / folder / file
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with Image.open(path) as photo:
        size = photo.size
        assert not photo.getexif().get_ifd(34665).get(36867)
    for trace in traces:
        assert all(0 <= x < size[0] and 0 <= y < size[1] for x, y in trace["pixels"])
    return dict(file=str(path.relative_to(Path.cwd())) if path.is_absolute() else str(path), url=url,
                credit=credit, sha256=digest, capture_date=None, size_px=size, traces=traces)


def main():
    portal = "https://odac.berkeley.edu/wayfinding/campus-buildings/morgan-hall"
    sources = [
        source("accessibility-photos", "5e3becec12d8d251e8.jpg",
               "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/img_0088.jpg?itok=EwAfjSkU",
               "UC Berkeley Office of Disability Access and Compliance",
               "d62cdfb222dbed8c0586c8990014ce4be7e7bb13ed37b7f1ab7bf27357fb61a9", [
                   dict(element="recessed dark glazed entrance with light-colored framing",
                        pixels=[[470, 363], [528, 365], [528, 439], [471, 441]]),
                   dict(element="open canopy mouth from left cheek to near right post",
                        pixels=[[437, 292], [579, 298], [574, 451], [437, 461]]),
                   dict(element="masonry wall bay around the upper rectangular 2-column sash",
                        pixels=[[547, 167], [648, 173], [646, 258], [546, 253]]),
                   dict(element="sash inside the selected wall bay",
                        pixels=[[560, 175], [634, 179], [633, 232], [559, 228]]),
               ]),
        source("accessibility-photos", "d3c802ef98d4750816.jpg",
               "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-2/buildings-2/Morgan-Building.jpg?itok=4NRzp3N3",
               "UC Berkeley Office of Disability Access and Compliance",
               "8fa7b33fde08741ad7888f50cbb81e745fc9dd206a3e23b110ca0af6d0e18f8d", [
                   dict(element="possible corresponding sash; identity across views unresolved",
                        pixels=[[758, 219], [806, 211], [809, 264], [759, 268]]),
                   dict(element="detached dark screen in front of facade; exclude from glazing trace",
                        pixels=[[0, 339], [935, 246], [949, 510], [0, 513]]),
               ]),
        source("photo-reference", "739d1134c40cbca4.jpg",
               "https://www.berkeley.edu/wp-content/uploads/2024/04/morgan.jpg", "UC Regents",
               "ccb33b070cdb1aeded2f008403c3416d8ec2a0fd4b9ffee8511ae7a766765e33", [
                   dict(element="forecourt screen and building mass visible beyond it",
                        pixels=[[0, 94], [118, 80], [118, 135], [0, 144]]),
               ]),
    ]
    host = load(HERE / "native-survey-probe.json")
    assert [row["edge"]["id"] for row in host["edges"]] == [
        "w24024680-e0002", "w24024680-e0004", "w24024680-e0006"
    ]
    for row in host["edges"]:
        assert any(part["key"] == "mesh_01750" for part in row["native_meshes"])
        assert any(part["key"] == "mesh_00087" for part in row["native_meshes"])
        assert row["native_modules"]
    assert host["raw_2021_points"] == len(np.load(HERE / "survey-2021.npy", mmap_mode="r"))
    review = dict(
        feature="w24024680", building="Morgan Hall", status="evidence_only",
        photo_page=portal, sources=sources, pixel_frame="Manual traces in full-resolution source pixels, x right, y down",
        survey=dict(dataset="CA_AlamedaCo_3_2021",
                    source_url="https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
                    acquisition_year=2021, raw_points=host["raw_2021_points"],
                    columns=["east_m", "south_m", "survey_elevation_m", "return_number", "number_of_returns", "point_source_id"],
                    probe="native-survey-probe.json", plan_view="survey-plan.png"),
        target=dict(candidate_edges=[row["edge"]["id"] for row in host["edges"]], selected_edge=None,
                    transform="For each candidate: map east,south = start + station*axis + depth*outward. "
                    "Map [east,elevation,south] to native studs by subtracting assembled origin, then dividing by meters per stud.",
                    origin_east_up_south_m=host["origin_east_up_south_m"], meters_per_stud=host["meters_per_stud"],
                    patch_dimensions_m=None),
        suppression=dict(applied=[], candidate_visuals="Procedural facade module IDs are listed by wall in the probe. "
                         "Only modules intersecting a future registered patch should be removed. "
                         "A true recess would also require a bounded cut in the wall finish and collision shell."),
        limits=["The photos show the dark glazed assembly at the back of a covered entry. The dark freestanding screen is a separate forecourt element.",
                "The second and third views corroborate the setting and sash family. Trees and screen obscure enough of the facade to prevent an unambiguous same-bay match.",
                "The survey locates apron returns and the mapped shell planes. It does not establish the station of the doorway or selected sash or the depth behind the canopy.",
                "No image-to-wall control points were resolved. Metric width, height, recess depth and suppression IDs therefore remain unset."],
        verification=dict(photo_hashes="3/3 receipts match", capture_dates="No DateTimeOriginal in 3/3 cached files",
                          native="3/3 candidate edges matched wall finish, collision, and procedural modules",
                          survey="Raw cached returns extracted and count replayed",
                          disposition="Do not integrate geometry from this evidence-only review."),
    )
    (HERE / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    print("PASS: three photo hashes and image bounds, three native wall traces and modules, survey array count")


if __name__ == "__main__":
    main()
