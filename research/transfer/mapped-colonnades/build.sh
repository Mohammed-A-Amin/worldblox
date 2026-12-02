set -eu
: "${1:?supply an output name under build}"
export PYTHONPATH=.:research/transfer/mapped-colonnades:research/transfer/mapped-columns:research/transfer/terrain-resolution:research/transfer/mapped-skylights:research/transfer/return-roofs
wbpy=${PYTHON:-python}
"$wbpy" research/transfer/entrance-routes/stair_trial.py --gated --shared --full --clip-grass --distribute --dem --post-spacing 3.584 --dsm --path-entries --skylights --mask-host --return-planes --campus-roofs --preserve-measured --risk-plane-gaps --short-flight --fit-landings --trim-approaches --batch-flights --guard-joins --balance-ends --guard-seams --grounded-treads --cut-support --junction-support --mapped-columns --masonry-profile --colonnades --gallery-floor --output "build/$1-base" > "/tmp/worldblox-$1-build.log" 2>&1
"$wbpy" research/berkeley/wall-observability/setback_trial.py "build/$1-base" "build/$1" > "/tmp/worldblox-$1-walls.log" 2>&1
