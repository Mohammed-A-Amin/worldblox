"""Write the local comparison report from the four-arm study and transfer receipts."""

import argparse
from pathlib import Path
from urllib.parse import quote

from realism_study import ARMS, GIANNINI, TELEGRAPH, read


def report(output):
    cities=output/"Transfer"
    rotterdam=read(cities/"Rotterdam/results.json")
    nairobi=read(cities/"Nairobi/results.json")
    entrance=read(output/GIANNINI/"registered-openings.json")
    shops=read(output/TELEGRAPH/"results.json")
    published=[]
    for place in (GIANNINI,TELEGRAPH):
        arm_data=read(output/place/"results.json")["arms"]
        assert arm_data["Baseline"]["triangle_sha256"]==arm_data["Materials"]["triangle_sha256"]
        assert arm_data["Geometry"]["triangle_sha256"]==arm_data["Both"]["triangle_sha256"]
        path=output/place/"Matched Studio views.jpg"
        preview=output/place/"GLB renders/Both - Across sidewalk.png"
        prior=output.parent/"worldblox-realism"/place/"Matched Studio views.jpg"
        if path.exists():
            gallery=f"[Four matched Studio views]({quote(place)}/Matched%20Studio%20views.jpg)"
        elif preview.exists() and prior.exists():
            gallery=(f"[Refined GLB render]({quote(place)}/GLB%20renders/Both%20-%20Across%20sidewalk.png) · "
                     f"[First-pass Studio sheet](../worldblox-realism/{quote(place)}/Matched%20Studio%20views.jpg)")
        else:
            gallery="Refined render pending."
        published.append(f"- **{place}** · {gallery} · "
                         f"[Open combined place]({quote(place)}/Both/Open%20in%20Roblox%20Studio.command)")
    lines=[
        "# Worldblox exterior realism experiment",
        "",
        "Four controlled Studio variants compare the campus pilot, facade geometry, physical-scale materials, and both changes. "
        "Each site uses the same frozen cameras and lighting across its variants. The reloaded triangle hashes match "
        "for baseline versus materials and for geometry versus the combined version.",
        "",
        "## Berkeley results",
        "",
        "| Variant | Giannini opening matches | Left window IoU | Door IoU | Right window IoU |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        row=entrance["arms"][arm]
        vals=[row["openings"][key]["iou"] for key in ("left_window","door","right_window")]
        lines.append(f"| {arm} | {row['matches']}/{row['eligible']} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} |")
    lines.extend([
        "",
        "The registered Giannini entrance uses existing measured aperture and backing geometry. The evaluator projects "
        "the aperture-boundary vertices read back from the exported scene into independently labeled frame 225. "
        "The baseline uses its exported pane and door outlines as aperture proxies. This measures one assisted entrance "
        "on a held-out view from the same acquisition.",
        "",
        f"The Telegraph geometry generated {shops['storefronts']} inferred storefront groups on actual retail frontages. "
        "Each group checks its local sidewalk and wall support. The default shell collision proxies match across all four arms. "
        "The added facade surface relief is decorative in these previews.",
        "",
        "The independent reviewer preferred the combined variant in both first-pass Studio galleries. "
        "The next pass used wider views, restored measured frame lines, and gave the deep reveals their own cut-stone finish. "
        "The roof shapes were held fixed during the controlled facade experiment.",
        "",
        *published,
        "",
        "## Geographic transfer",
        "",
        f"- **Rotterdam.** Reused all {rotterdam['surveyed_faces']} source triangles from "
        f"{rotterdam['preserved_building_parts']} modeled parts and applied a shared wall finish. Reopened world-space roof "
        "and wall triangles match the source exactly. The finish is inferred. [3DBAG source and credit](https://docs.3dbag.nl/en/copyright/) "
        "· [Transfer receipt](Transfer/Rotterdam/results.json) · [Open in Studio](Transfer/Rotterdam/Both/Open%20in%20Roblox%20Studio.command)",
        f"- **Nairobi.** Preserved the source assembly's {nairobi['map_features']} building feature records "
        f"and {nairobi['building_nodes']} building shell nodes. Added supported base/eave relief on "
        f"{nairobi['attached_wall_bands']} wall edges without facade photos. The detail and finish are inferred. "
        "[Transfer receipt](Transfer/Nairobi/results.json) · [Open in Studio](Transfer/Nairobi/Both/Open%20in%20Roblox%20Studio.command)",
        "",
        "These blocks exercise different evidence paths. Independent measurements of Nairobi facade openings "
        "and an assessment on a larger set of previously unseen cities are still needed to claim accuracy at worldwide scale.",
    ])
    (output/"Worldblox realism report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    report(parser.parse_args().output)
