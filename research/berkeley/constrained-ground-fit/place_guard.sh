#!/bin/sh
set -eu
export PYTHONPATH=.
build=$1
out=$2
validator=$3
sha=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["assembly_sha256"])' "$build/manifest.json")
python research/berkeley/south-hall/place_in_campus.py "$build" build/south-hall-final --validator-module "$validator" --campus-sha256 "$sha" --output "$build/with-south-hall.glb"
python research/berkeley/circulation-refinement/evaluate.py --build "$build" --patch-dir "$out/tops" --output "$out/guard-measurements.json"
python research/berkeley/circulation-refinement/assemble.py "$build" "$out/tops" "$out/guard-measurements.json" "$out/guarded-campus.glb"
