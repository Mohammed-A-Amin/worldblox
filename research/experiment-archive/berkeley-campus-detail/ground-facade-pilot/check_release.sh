#!/bin/zsh
set -eu
root=build/berkeley-campus-detail
candidate="$root/ground-photo-campus"
log="$root/ground-photo-campus-release.log"
while [[ ! -s "$candidate/Generation evidence.json" ]]; do
  if rg -q '^Traceback' "$log"; then
    tail -22 "$log"
    exit 1
  fi
  sleep 8
done
export PYTHONPATH=.:research/berkeley/accuracy-pilot:/private/tmp/worldblox-native-deps-IwptJI
export OPENBLAS_NUM_THREADS=1
py=/private/tmp/worldblox-rohit-test-env-ublrKx/bin/python
pilot="$root/ground-facade-pilot"
"$py" -u research/berkeley/accuracy-pilot/grade_ground_photo_facade.py "$root/refined" "$candidate" build/wall-observability "$candidate/bancroft-photo-grade.json" > "$candidate/bancroft-photo-grade.log" 2>&1 &
photo_id=$!
"$py" -u research/berkeley/accuracy-pilot/audit_native_campus.py "$candidate" "$candidate/campus-audit.json" > "$candidate/campus-audit.log" 2>&1 &
audit_id=$!
"$py" -u "$pilot/export_view.py" "$candidate" "$pilot/matched-after" > "$pilot/matched-after.log" 2>&1 &&
  /Applications/Blender.app/Contents/MacOS/Blender -b -t 3 --python "$pilot/render_ground_views.py" -- "$pilot/matched-after" >> "$pilot/matched-after.log" 2>&1 &
render_id=$!
wait "$photo_id"
wait "$audit_id"
wait "$render_id"
