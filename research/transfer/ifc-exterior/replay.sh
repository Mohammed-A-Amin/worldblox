#!/bin/sh
# Run from the WorldBlox project root with the optional IfcOpenShell environment active.
set -eu
export PYTHONPATH=.
A=build/nijmegen-ifc
B=build/digitalhub-ifc
C=build/digitalhub-ifc-corroborated
mkdir -p "$A" "$B" "$C"
N=openBIMstandards/Archive-DataSetSchependomlaan
NR=e6971d897b60f04ea28b4e3f2acf80d05f269197
F='Design%20model%20IFC/IFC%20Schependomlaan.ifc'
S='Point%20Clouds/Week%2030/LAS/De%20Schepen%20week%2030_t.las'
D=RWTH-E3D/DigitalHub
DR=36565d529b4dadeca625de2b793d7e16700171e9
V=Version_2/DigitalHub_FM-ARC_v2.ifc
R=Version_1/FM_ARC_DigitalHub_with_SB_v1.ifc
fetch() {
    if [ ! -s "$2" ]; then
        curl -fsSL "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}
fetch "https://raw.githubusercontent.com/$N/$NR/$F?raw=1" "$A/design.ifc"
fetch "https://media.githubusercontent.com/media/$N/$NR/$S?artifact=full" "$A/week30.las"
fetch "https://raw.githubusercontent.com/$D/$DR/$V" "$B/architecture.ifc"
fetch "https://raw.githubusercontent.com/$D/$DR/$R" "$B/space-boundaries-v1.ifc"
fetch "https://raw.githubusercontent.com/$D/$DR/LICENSE" "$B/LICENSE"
cp "$B/LICENSE" "$C/LICENSE"
python -m worldblox.ifc_exterior "$A/design.ifc" "$A/exterior.glb" \
    --source-url "https://github.com/$N/blob/$NR/$F" \
    --credit '© original owners, Dataset Schependomlaan. Design IFC by ROOT bv for Hendriks Bouw en Ontwikkeling. Dataset collected by Stijn van Schaijk.' \
    --license-url https://creativecommons.org/licenses/by/4.0/
verify=research/transfer/ifc-exterior/verify.py
python "$verify" "$A/design.ifc" "$A"
python research/transfer/ifc-exterior/scan_check.py "$A"
export_hub() {
    out=$1
    shift
    python -m worldblox.ifc_exterior "$B/architecture.ifc" "$out/exterior.glb" \
        --source-url "https://github.com/$D/blob/$DR/$V" \
        --credit 'Copyright (c) 2020 RWTH Aachen University - E3D Institute of Energy Efficiency and Sustainable Building' \
        --license-url "https://github.com/$D/blob/$DR/LICENSE" "$@"
}
export_hub "$B"
python "$verify" "$B/architecture.ifc" "$B"
export_hub "$C" --boundary-reference "$B/space-boundaries-v1.ifc" --boundary-url "https://github.com/$D/blob/$DR/$R"
python "$verify" "$B/architecture.ifc" "$C" --boundary-reference "$B/space-boundaries-v1.ifc"
