#!/bin/zsh
set -eu
root=build/berkeley-campus-detail
candidate="${1:-$root/ground-photo-campus-v3}"
log="$root/ground-photo-campus-v3.log"
while [[ ! -s "$candidate/Generation evidence.json" ]]; do
  if rg -q '^Traceback' "$log"; then
    tail -25 "$log"
    exit 1
  fi
  sleep 8
done
export PYTHONPATH=.:research/berkeley/accuracy-pilot:/private/tmp/worldblox-native-deps-IwptJI
export OPENBLAS_NUM_THREADS=1
py=/private/tmp/worldblox-rohit-test-env-ublrKx/bin/python
pilot="$root/ground-facade-pilot"
render_path="$pilot/matched-${candidate:t}"
place="$candidate/Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
manifest="$candidate/Rebuilt/geometry/manifest.json"
"$py" -u research/berkeley/accuracy-pilot/grade_ground_photo_facade.py "$root/refined" "$candidate" build/wall-observability "$candidate/bancroft-photo-grade.json" > "$candidate/bancroft-photo-grade.log" 2>&1 &
photo_id=$!
"$py" -u research/berkeley/accuracy-pilot/audit_ground_photo_payload.py "$candidate" "$candidate/photo-payload-audit.json" > "$candidate/photo-payload-audit.log" 2>&1 &
audit_id=$!
"$py" -u research/berkeley/accuracy-pilot/native_valley_portals.py "$place" "$manifest" "$root/area-reviews/45/valley-north-portals-assembled.glb" > "$candidate/valley-portal-audit.json" &
valley_id=$!
"$py" -u research/berkeley/accuracy-pilot/native_zellerbach_front.py "$place" "$manifest" "$root/area-reviews/51/upper-safety/zellerbach-upper.glb" > "$candidate/zellerbach-audit.json" &
zellerbach_id=$!
"$py" -u research/berkeley/accuracy-pilot/audit_native_campus.py "$candidate" "$candidate/campus-audit.json" > "$candidate/campus-audit.log" 2>&1 &
campus_id=$!
"$py" -u "$pilot/export_view.py" "$candidate" "$render_path" > "$render_path.log" 2>&1 &&
  /Applications/Blender.app/Contents/MacOS/Blender -b -t 3 --python "$pilot/render_ground_views.py" -- "$render_path" >> "$render_path.log" 2>&1 &
render_id=$!
wait "$photo_id"
wait "$audit_id"
wait "$valley_id"
wait "$zellerbach_id"
wait "$campus_id"
wait "$render_id"
